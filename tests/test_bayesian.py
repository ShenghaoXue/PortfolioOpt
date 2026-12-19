import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po


def test_normal_inverse_wishart_against_exact_posterior(history):
    x = history.iloc[:40, :3]
    n, d = x.shape
    mu0, k0, extra = 0.002, 12, 6.0
    target = history.iloc[50:, :3].cov()
    post = po.sample_posterior(
        x,
        model="niw",
        seed=202,
        prior_mean=mu0,
        mean_strength=k0,
        covariance_strength=extra,
        prior_covariance=target.iloc[::-1, ::-1],
        draws=1500,
        chains=4,
        warmup=0,
        periods_per_year=12,
    )
    bar = x.mean().to_numpy()
    location = (n * bar + k0 * mu0) / (k0 + n)
    psi = extra * target.to_numpy() + (n - 1) * x.cov().to_numpy()
    psi += (k0 * n) / (k0 + n) * np.outer(bar - mu0, bar - mu0)
    expected_cov = psi / (n + extra)
    standard_error = np.sqrt(expected_cov.diagonal() / ((k0 + n) * 6000))
    assert np.max(np.abs(post.mean_draws.mean(axis=(0, 1)) - location) / standard_error) < 4
    np.testing.assert_allclose(
        post.covariance_draws.mean(axis=(0, 1)), expected_cov, atol=0.015 * expected_cov.max()
    )
    np.testing.assert_allclose(
        post.predictive.covariance / 12,
        expected_cov * (1 + 1 / (k0 + n)),
        atol=0.015 * expected_cov.max(),
    )
    np.testing.assert_allclose(
        post.predictive_returns.cov(),
        expected_cov * (1 + 1 / (n + k0)),
        atol=0.06 * expected_cov.max(),
    )
    assert post.diagnostics.rhat.max() < 1.01
    assert post.diagnostics.ess_bulk.min() > 2000
    assert post.diagnostics.ess_tail.min() > 2000
    assert post.diagnostics.shape == (2 * d + d * (d - 1) // 2, 3)
    assert not post.hyperparameter_draws


@pytest.mark.parametrize("model", ["hierarchical", "student_t"])
def test_hierarchical_draws_reproducible_and_integrated(history, model):
    x = history.iloc[:120, :3]
    options = dict(model=model, seed=42, periods_per_year=12, draws=400, chains=3, warmup=150)
    post = po.sample_posterior(x, **options)
    repeat = po.sample_posterior(x, **options)
    np.testing.assert_array_equal(post.mean_draws, repeat.mean_draws)
    pd.testing.assert_frame_equal(post.predictive_returns, repeat.predictive_returns)
    assert post.mean_draws.shape == (3, 400, 3)
    assert post.covariance_draws.shape == (3, 400, 3, 3)
    assert not np.array_equal(post.mean_draws[0], post.mean_draws[1])
    assert np.linalg.eigvalsh(post.covariance_draws).min() > 0
    assert post.hyperparameter_draws["scale_multiplier"].min() > 0
    assert np.std(post.hyperparameter_draws["common_mean"]) > 0
    assert post.diagnostics.rhat.max() < 1.04
    assert np.isfinite(post.diagnostics.to_numpy()).all()
    total = post.covariance_draws.mean((0, 1)) + np.cov(post.mean_draws.reshape(-1, 3).T, ddof=0)
    np.testing.assert_allclose(post.predictive.covariance, 12 * total)
    np.testing.assert_allclose(post.predictive.expected_returns, post.mean_draws.mean((0, 1)) * 12)
    intervals = post.mean_intervals(0.90)
    assert (intervals.lower < intervals["median"]).all()
    assert (intervals.upper > intervals["median"]).all()
    assert po.mean_variance(post.predictive, "utility").weights.sum() == pytest.approx(1)
    assert po.minimum_cvar(
        post.predictive_returns, periods_per_year=12
    ).weights.sum() == pytest.approx(1)


def test_student_t_downweights_isolated_outlier():
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(rng.normal(0, 0.01, (80, 1)), columns=["A"])
    frame.iloc[10, 0] = 0.5
    target = pd.DataFrame([[0.0001]], index=["A"], columns=["A"])
    settings = dict(
        seed=431, warmup=100, draws=500, chains=2, prior_covariance=target, periods_per_year=1
    )
    gaussian = po.sample_posterior(frame, model="hierarchical", **settings)
    heavy = po.sample_posterior(frame, model="student_t", **settings)
    assert heavy.predictive.expected_returns.A < gaussian.predictive.expected_returns.A - 0.003
    assert heavy.predictive.covariance.iloc[0, 0] < gaussian.predictive.covariance.iloc[0, 0]
    assert heavy.mean_draws.shape == (2, 500, 1)
    assert len(heavy.diagnostics) == 4


def test_invalid_priors_and_chain_controls(history):
    for bad in [
        {"model": "unknown"},
        {"chains": 1},
        {"draws": 0},
        {"warmup": -1},
        {"seed": True},
        {"model": "student_t", "student_df": 2},
        {"mean_strength": 0},
        {"covariance_strength": -1},
    ]:
        with pytest.raises(ValueError):
            po.sample_posterior(history, **bad)
    with pytest.raises(ValueError, match="positive definite"):
        po.sample_posterior(history.assign(Cash=0))
