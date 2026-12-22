import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po


def test_separate_means_and_equilibrium(history):
    annual = 12
    x = history + np.array([0.004, -0.004, 0.0, 0.002])
    m = x.mean()
    d = m - m.mean()
    v = x.var(ddof=1).mean() / len(x)
    expected = annual * (m.mean() + max(0, 1 - v / d.dot(d)) * d)
    np.testing.assert_allclose(po.james_stein(x, periods_per_year=annual), expected)
    np.testing.assert_allclose(po.james_stein(x.iloc[:, :3]), 252 * m.iloc[:3])
    tied = pd.DataFrame([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]], columns=list("ABCD"))
    np.testing.assert_allclose(po.james_stein(tied, periods_per_year=1), 1.5)
    a = po.estimate(
        x, method="ewma", half_life=13, mean_method="arithmetic", periods_per_year=annual
    )
    b = po.estimate(x, method="sample", half_life=13, mean_method="ewma", periods_per_year=annual)
    np.testing.assert_allclose(a.expected_returns, m * annual)
    np.testing.assert_allclose(
        b.expected_returns, np.average(x, axis=0, weights=2 ** (np.arange(len(x)) / 13)) * annual
    )
    np.testing.assert_allclose(b.covariance, x.cov() * annual)
    np.testing.assert_allclose(
        a.covariance, np.cov(x.T, aweights=2 ** (np.arange(len(x)) / 13)) * annual
    )
    market = pd.Series([0.2, 0.3, 0.4, 0.1], index=x.columns)
    implied = po.equilibrium_returns(
        a.covariance, market[::-1], risk_free_rate=0.01, risk_aversion=4
    )
    np.testing.assert_allclose(implied, 0.01 + 4 * a.covariance @ market)


@pytest.mark.parametrize(("theta", "k"), [(0, 1), (1, 1), (0.3, 2), (0.6, 4), (1, 4)])
def test_weighted_projection(history, theta, k):
    x = history.add([0.02, 0.0, 0.0, -0.01])
    m = x.mean().to_numpy()
    c = np.cov(x.T, ddof=0)
    _, vec = np.linalg.eigh(theta * c + (1 - theta) * np.outer(m, m))
    projection = vec[:, -k:] @ vec[:, -k:].T
    residual = np.eye(len(m)) - projection
    forecast = po.weighted_pca_moments(x, n_components=k, theta=theta, periods_per_year=7)
    np.testing.assert_allclose(forecast.expected_returns, 7 * projection @ m, atol=1e-13)
    np.testing.assert_allclose(
        forecast.covariance,
        7 * (projection @ c @ projection + np.diag((residual @ c @ residual).diagonal())),
        atol=1e-13,
    )


def test_weighted_rank(history):
    for theta, k in [(-1, 1), (0, 2), (1, 4), (0.5, 5)]:
        with pytest.raises(ValueError):
            po.weighted_pca_moments(history.iloc[:4], n_components=k, theta=theta)
    with pytest.raises(ValueError, match="rank"):
        po.weighted_pca_moments(history.assign(duplicate=history.Growth), n_components=5, theta=1)
    with pytest.raises(ValueError, match="rank"):
        po.weighted_pca_moments(history * 0, n_components=1, theta=0)


def test_reciprocal_tail_is_not_portfolio_cvar():
    data = pd.DataFrame([(-0.2, 0), (0.1, -0.1)] + [(0.01, 0.01)] * 18, columns=["A", "B"])
    inverse = po.inverse_risk(data, "CVaR")
    cvar = po.minimum_cvar(data)
    np.testing.assert_allclose(inverse.weights, [1 / 3, 2 / 3])
    np.testing.assert_allclose(cvar.weights, [0.25, 0.75], atol=1e-7)
    assert cvar.diagnostics["cvar"] == pytest.approx(0.05)


def test_active_projection_and_profiles():
    for n in [19, 20, 21, 5000]:
        lo, hi = po.active_bounds(n)
        assert 1 - n * lo == pytest.approx(0.05 if n == 19 else 0)
        assert hi == 0.8
    raw = dict(zip([f"X{i}" for i in range(20)], [2] + [1] * 19, strict=True))
    np.testing.assert_allclose(po.active_budget(raw), 0.05)
    np.testing.assert_allclose(po.active_budget(raw, lower=0), np.array(list(raw.values())) / 21)
    np.testing.assert_allclose(
        po.active_budget(raw, lower=0, upper=0.06), [0.06] + [0.94 / 19] * 19
    )
    np.testing.assert_allclose(po.active_budget({"A": -1, "B": 0}), 0.5)
    with pytest.raises(ValueError, match="N=20"):
        po.active_budget(raw, lower=0.06)
    for profile, expected in [
        ("15_80_05", [0.075, 0.075, 0.8, 0.05]),
        ("07_90_03", [0.035, 0.035, 0.9, 0.03]),
    ]:
        np.testing.assert_allclose(
            po.class_budget(
                {
                    "A": "Mainland Equities",
                    "B": "Mainland Equities",
                    "C": "Bonds",
                    "D": "Hong Kong Equities",
                },
                profile,
            ),
            expected,
        )


def test_class_totals_include_cash():
    limits = po.Constraints(
        asset_classes={"A": "Equity", "B": "Equity", "C": "Bonds"},
        cash_weight=0.1,
        class_bounds={"Equity": {"lower": 0.2, "upper": 0.6}, "Cash": {"upper": 0.1}},
    )
    for vector in [[0.5, 0.1, 0.3], [0, 0.2, 0.7]]:
        limits.check(dict(zip("ABC", vector, strict=True)))
    with pytest.raises(po.OptimizationError, match="Equity"):
        limits.check({"A": 0.35, "B": 0.30, "C": 0.25})


def test_dense_two_asset_grid_all_convex_objectives():
    names = list("AB")
    means = pd.Series([0.08, 0.12], index=names)
    cov = pd.DataFrame([[0.02, 0.006], [0.006, 0.045]], index=names, columns=names)
    moments = po.Moments(means, cov)
    grid = np.linspace(0, 1, 100001)
    candidates = np.column_stack([grid, 1 - grid])
    mu = candidates @ means.to_numpy()
    vol = np.sqrt(np.sum(candidates * (candidates @ cov.to_numpy()), axis=1))
    target = pd.Series([0.37, 0.63], index=names)
    delta = candidates - target.to_numpy()
    scenarios = (
        pd.DataFrame([[-12, 2], [4, -7], [-3, 3], [9, 1], [3, -2], [1, 7]], columns=names) / 100
    )
    outcomes = scenarios.to_numpy() @ candidates.T
    losses = np.sort(-outcomes, axis=0)[::-1]
    for solution, criterion in [
        (po.mean_variance(moments), vol**2),
        (po.mean_variance(moments, "utility", risk_aversion=4), 2 * vol**2 - mu),
        (po.mean_variance(moments, "max_return"), -mu),
        (po.mean_variance(moments, "max_sharpe", risk_free_rate=0.03), -(mu - 0.03) / vol),
        (po.maximum_diversification(moments), -(candidates @ np.sqrt(np.diag(cov))) / vol),
        (
            po.minimum_tracking_error(moments, target),
            np.sum(delta * (delta @ cov.to_numpy()), axis=1),
        ),
        (po.minimum_cvar(scenarios, confidence=0.75), (losses[0] + 0.5 * losses[1]) / 1.5),
        (po.scenario_utility(scenarios, risk_aversion=4), np.exp(-4 * outcomes).mean(axis=0)),
    ]:
        assert solution.weights.A == pytest.approx(grid[np.argmin(criterion)], abs=1e-5)
    for measure in ("downside", "fourth_moment"):
        result = po.scenario_risk_parity(scenarios, {"A": 0.4, "B": 0.6}, measure=measure)

        def risk(w, measure=measure):
            r = scenarios.to_numpy() @ w
            return (
                np.sqrt(np.mean(r.clip(max=0) ** 2))
                if measure == "downside"
                else np.mean((r - r.mean()) ** 4) ** 0.25
            )

        w = result.weights.to_numpy()
        grad = np.array([(risk(w + step) - risk(w - step)) / 2e-6 for step in np.eye(2) * 1e-6])
        np.testing.assert_allclose(w * grad / risk(w), [0.4, 0.6], rtol=0, atol=1e-7)
