"""Reproducible Gibbs inference for multivariate portfolio returns."""

from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
import pandas as pd
from arviz_stats.base import array_stats
from scipy.stats import invwishart

from ._validation import covariance_array, integer, observations, positive, scalar
from .estimation import Moments, _moments

Model = Literal["niw", "hierarchical", "student_t"]


@dataclass(frozen=True)
class BayesianPosterior:
    """One-period posterior draws with leading chain and draw axes.

    covariance_draws are conditional return covariances, including the Student-t
    variance multiplier. predictive includes parameter uncertainty and uses
    the same linear annualization as estimate(). predictive_returns contains
    one independent future observation conditional on each retained draw.
    """

    model: Model
    mean_draws: np.ndarray
    covariance_draws: np.ndarray
    hyperparameter_draws: dict[str, np.ndarray]
    predictive: Moments
    predictive_returns: pd.DataFrame

    seed: int | None

    @property
    def posterior_mean(self) -> pd.Series:
        return self.predictive.expected_returns

    @cached_property
    def conditional_covariance(self) -> pd.DataFrame:
        """Posterior expectation of conditional covariance, annualized linearly."""
        assets = self.predictive.assets
        return pd.DataFrame(
            self.covariance_draws.mean(axis=(0, 1)) * self.predictive.periods_per_year,
            index=assets,
            columns=assets,
        )

    @cached_property
    def mean_covariance(self) -> pd.DataFrame:
        """Uncertainty of the one-period mean, in the same units as predictive risk."""
        return self.predictive.covariance - self.conditional_covariance

    @property
    def predictive_covariance(self) -> pd.DataFrame:
        return self.predictive.covariance

    @cached_property
    def diagnostics(self) -> pd.DataFrame:
        """Rank-normalized split R-hat, bulk ESS and tail ESS for fitted parameters."""
        assets = self.predictive.assets
        vol = np.sqrt(self.covariance_draws.diagonal(axis1=-2, axis2=-1))
        parts = [self.mean_draws, vol]
        names = [f"mean[{k}]" for k in assets] + [f"sd[{k}]" for k in assets]
        i, j = np.tril_indices(len(assets), k=-1)
        if len(i):
            parts.append(self.covariance_draws[:, :, i, j] / (vol[:, :, i] * vol[:, :, j]))
            names += [f"corr[{assets[a]},{assets[b]}]" for a, b in zip(i, j, strict=True)]
        for key, values in self.hyperparameter_draws.items():
            parts.append(values[:, :, None])
            names.append(key)
        samples = np.concatenate(parts, axis=-1)
        return pd.DataFrame(
            {
                "rhat": array_stats.rhat(samples, chain_axis=0, draw_axis=1, method="rank"),
                "ess_bulk": array_stats.ess(samples, chain_axis=0, draw_axis=1, method="bulk"),
                "ess_tail": array_stats.ess(
                    samples, chain_axis=0, draw_axis=1, method="tail", prob=(0.05, 0.95)
                ),
            },
            index=names,
        )

    def mean_intervals(self, level: float = 0.95) -> pd.DataFrame:
        """Equal-tailed credible intervals for annual arithmetic mean returns."""
        if not 0 < scalar(level, "level") < 1:
            raise ValueError("level must lie in (0, 1)")
        p = (1 - level) / 2
        values = np.quantile(self.mean_draws, [p, 0.5, 1 - p], axis=(0, 1))
        return pd.DataFrame(
            values.T * self.predictive.periods_per_year,
            index=self.predictive.assets,
            columns=["lower", "median", "upper"],
        )


def sample_posterior(
    returns: pd.DataFrame,
    *,
    model: Model = "hierarchical",
    periods_per_year: int = 252,
    draws: int = 1000,
    warmup: int = 500,
    chains: int = 4,
    seed: int | None = None,
    prior_mean: float = 0.0,
    mean_strength: float | None = None,
    prior_covariance: pd.DataFrame | None = None,
    covariance_strength: float = 3.0,
    student_df: float = 6.0,
) -> BayesianPosterior:
    """Fit a Gaussian NIW, hierarchical Gaussian or hierarchical Student-t model.

    Inputs and priors are in one-period units. Conditional on the covariance
    scale S, the prior for the mean is Normal(m * 1, S / mean_strength).
    The NIW model fixes m and the covariance multiplier. Hierarchical models
    learn both by Gibbs sampling. The Student-t model also samples the latent
    observation precisions. See docs/methods.md for the full conditionals.

    Defaults use empirical Bayes: the diagonal of the sample covariance is
    the target, and the mean prior carries 10% of the window's sample size.
    Pass explicit priors to avoid estimating these from the same sample.
    """
    data = observations(returns)
    annual = integer(periods_per_year, "periods_per_year")
    settings = _prepare_sampler(
        data.columns,
        model=model,
        draws=draws,
        warmup=warmup,
        chains=chains,
        seed=seed,
        prior_mean=prior_mean,
        mean_strength=mean_strength,
        prior_covariance=prior_covariance,
        covariance_strength=covariance_strength,
        student_df=student_df,
    )
    return _fit_posterior(data, annual, **settings)


def _prepare_sampler(
    assets: pd.Index,
    *,
    model: Model,
    draws: int,
    warmup: int,
    chains: int,
    seed: int | None,
    prior_mean: float,
    mean_strength: float | None,
    prior_covariance: pd.DataFrame | None,
    covariance_strength: float,
    student_df: float,
) -> dict:
    if model not in ("niw", "hierarchical", "student_t"):
        raise ValueError(f"unknown Bayesian model {model!r}")
    target = None
    if prior_covariance is not None:
        target = covariance_array(prior_covariance, assets, "prior_covariance")
        if np.linalg.eigvalsh(target)[0] <= 0:
            raise ValueError("prior covariance must be positive definite")
    if model == "student_t" and scalar(student_df, "student_df") <= 2:
        raise ValueError("student_df must exceed 2 for a finite covariance")
    return dict(
        model=model,
        draws=integer(draws, "draws", 8),
        warmup=integer(warmup, "warmup", 0),
        chains=integer(chains, "chains", 2),
        seed=None if seed is None else integer(seed, "seed", 0),
        m0=scalar(prior_mean, "prior_mean"),
        strength=positive(covariance_strength, "covariance_strength"),
        mean_strength=None if mean_strength is None else positive(mean_strength, "mean_strength"),
        target=target,
        student_df=student_df,
    )


def _fit_posterior(
    data: pd.DataFrame,
    annual: int,
    *,
    model: Model,
    draws: int,
    warmup: int,
    chains: int,
    seed: int | None,
    m0: float,
    strength: float,
    mean_strength: float | None,
    target: np.ndarray | None,
    student_df: float,
) -> BayesianPosterior:
    x = data.to_numpy()
    n, d = x.shape
    kappa = 0.1 * n if mean_strength is None else mean_strength
    if target is None:
        target = np.diag(x.var(axis=0, ddof=1))
        if np.any(target.diagonal() <= 0) or np.any(np.ptp(x, axis=0) == 0):
            raise ValueError("empirical prior covariance must be positive definite")
    heavy = model == "student_t"
    variance_multiplier = student_df / (student_df - 2) if heavy else 1.0
    nu0 = d + 1 + strength
    prior_scale = target * (strength / variance_multiplier)
    mean_prior_var = np.mean(target.diagonal())
    hierarchical = model != "niw"

    means = np.empty((chains, draws, d))
    covariances = np.empty((chains, draws, d, d))
    hyper = {}
    if hierarchical:
        hyper = {key: np.empty((chains, draws)) for key in ("common_mean", "scale_multiplier")}
    streams = np.random.SeedSequence(seed).spawn(chains + 1)
    ones = np.ones(d)
    fixed_bar = x.mean(axis=0)
    fixed_scatter = (x - fixed_bar).T @ (x - fixed_bar)
    identity = np.eye(d)
    for chain in range(chains):
        rng = np.random.default_rng(streams[chain])
        center = rng.normal(m0, np.sqrt(mean_prior_var)) if hierarchical else m0
        multiplier = rng.gamma(2, 0.5) if hierarchical else 1.0
        precision = np.ones(n)
        for iteration in range(warmup + draws):
            if heavy:
                mass = precision.sum()
                bar = precision @ x / mass
                residual = x - bar
                scatter = (residual.T * precision) @ residual
            else:
                mass, bar, scatter = n, fixed_bar, fixed_scatter

            # Draw (S, mu) as a block, integrating mu out of the first step.
            # For latent t precisions the determinant exponent counts n rows,
            # while the mean precision uses the sum of the row precisions.
            total = mass + kappa
            gap = bar - center
            scale = multiplier * prior_scale + scatter + (mass * kappa / total) * np.outer(gap, gap)
            sigma = np.atleast_2d(invwishart.rvs(df=nu0 + n, scale=scale, random_state=rng))
            mu = (mass * bar + kappa * center) / total
            mu += np.linalg.cholesky(sigma) @ rng.normal(size=d) / np.sqrt(total)

            if hierarchical:
                inverse = np.linalg.solve(sigma, identity)
                direction = inverse @ ones
                variance = 1 / (kappa * direction.sum() + 1 / mean_prior_var)
                location = variance * (kappa * direction @ mu + m0 / mean_prior_var)
                center = rng.normal(location, np.sqrt(variance))
                rate = 2 + 0.5 * np.sum(prior_scale * inverse.T)
                multiplier = rng.gamma(2 + 0.5 * d * nu0, 1 / rate)
            if heavy:
                residual = x - mu
                distance = np.sum((residual @ inverse) * residual, axis=1)
                precision = rng.gamma((student_df + d) / 2, 2 / (student_df + distance))

            if iteration >= warmup:
                idx = (chain, iteration - warmup)
                means[idx] = mu
                covariances[idx] = variance_multiplier * sigma
                if hierarchical:
                    hyper["common_mean"][idx] = center
                    hyper["scale_multiplier"][idx] = multiplier

    # Total covariance is E[Cov(r | parameters)] + Cov(E[r | parameters]).
    center = means.mean(axis=(0, 1))
    centered = means.reshape(-1, d) - center
    covariance = covariances.mean(axis=(0, 1)) + centered.T @ centered / (draws * chains)
    moments = _moments(data.columns, annual * center, annual * covariance, annual)
    rng = np.random.default_rng(streams[-1])
    shocks = rng.normal(size=means.shape)
    if heavy:
        shocks *= np.sqrt(student_df / rng.chisquare(student_df, size=(*means.shape[:2], 1)))
    chol = np.linalg.cholesky(covariances / variance_multiplier)
    scenarios = means + np.einsum("...ij,...j->...i", chol, shocks)
    return BayesianPosterior(
        model,
        means,
        covariances,
        hyper,
        moments,
        pd.DataFrame(scenarios.reshape(-1, d), columns=data.columns),
        seed,
    )
