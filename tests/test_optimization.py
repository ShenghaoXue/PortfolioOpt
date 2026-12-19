import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po


def test_markowitz_closed_forms(diagonal):
    cov = diagonal.covariance.to_numpy()
    mu = diagonal.expected_returns.to_numpy()
    unit = np.ones(3)
    inv_one = np.linalg.solve(cov, unit)
    gmv = inv_one / inv_one.sum()
    np.testing.assert_allclose(po.mean_variance(diagonal).weights, gmv, atol=1e-7)
    excess = np.linalg.solve(cov, mu - 0.02)
    sharpe = po.mean_variance(diagonal, "max_sharpe", risk_free_rate=0.02)
    np.testing.assert_allclose(sharpe.weights, excess / excess.sum(), atol=1e-7)
    assert sharpe.diagnostics["ratio"] == pytest.approx(sharpe.sharpe(0.02))
    gamma = 7
    adjustment = (inv_one @ mu - gamma) / inv_one.sum()
    optimum = np.linalg.solve(cov, mu - adjustment) / gamma
    assert min(optimum) > 0
    utility = po.mean_variance(diagonal, "utility", risk_aversion=gamma)
    np.testing.assert_allclose(utility.weights, optimum, atol=1e-7)
    np.testing.assert_allclose(
        po.maximum_diversification(diagonal).weights,
        po.inverse_volatility(diagonal).weights,
        atol=1e-7,
    )


def test_return_volatility_and_frontier(diagonal):
    target = po.mean_variance(diagonal, target_return=0.10)
    assert target.expected_return == pytest.approx(0.1, abs=1e-8)
    dual = po.mean_variance(diagonal, "max_return", target_volatility=target.volatility)
    assert dual.expected_return == pytest.approx(0.1, abs=1e-7)
    pts = po.efficient_frontier(diagonal, points=8)
    assert len(pts) == 8
    assert np.all(np.diff([p.volatility for p in pts]) > 0)
    np.testing.assert_allclose(
        [p.expected_return for p in pts], np.linspace(pts[0].expected_return, 0.12, 8), atol=1e-7
    )
    flat = po.Moments(diagonal.expected_returns * 0, diagonal.covariance)
    assert len(po.efficient_frontier(flat)) == 1


@pytest.mark.parametrize("objective", ["utility", "min_variance", "max_return", "max_sharpe"])
def test_feasible_intersection_and_label_alignment(diagonal, objective):
    previous = pd.Series({"B": 0.2, "A": 0.5, "C": 0.3})
    limits = po.Constraints(
        lower={"B": 0.12},
        upper={"A": 0.48},
        exposures=(
            po.Exposure.group(["B", "C"], upper=0.65),
            po.Exposure({"C": 1, "B": -1}, lower=-0.3),
        ),
        previous=previous,
        max_turnover=0.20,
        benchmark=previous,
        max_tracking_error=0.02,
    )
    result = po.mean_variance(
        diagonal, objective, constraints=limits, target_return=0.075, target_volatility=0.15
    )
    w = result.weights
    delta = (w - previous).reindex(diagonal.assets)
    assert 0.35 - 1e-7 <= w.A <= 0.48 + 1e-7
    assert w.B >= 0.12 - 1e-7 and w.C - w.B >= -0.30 - 1e-7
    assert result.volatility <= 0.15 + 1e-7 and result.expected_return >= 0.075 - 1e-7
    assert delta.abs().sum() <= 0.20 + 1e-7
    assert np.sqrt(delta @ diagonal.covariance @ delta) <= 0.02 + 1e-7


def test_gross_exposure_and_tracking(diagonal):
    short = po.Constraints(lower=-0.5, upper=1.5, max_gross=1.4)
    leveraged = po.mean_variance(diagonal, "max_return", constraints=short)
    np.testing.assert_allclose(leveraged.weights, [-0.2, 0, 1.2], atol=1e-7)
    monitor = po.minimum_tracking_error(
        diagonal, leveraged.weights, constraints=po.Constraints(upper=0.6)
    )
    delta = leveraged.weights - monitor.weights
    assert monitor.weights.C == pytest.approx(0.6, abs=1e-7)
    assert monitor.diagnostics["tracking_error"] == pytest.approx(
        np.sqrt(delta @ diagonal.covariance @ delta)
    )


def test_robust_objective_and_l2(diagonal):
    nominal = po.mean_variance(diagonal, "utility")
    robust = po.mean_variance(diagonal, "utility", mean_uncertainty=diagonal.covariance / 4)
    assert robust.volatility < nominal.volatility
    assert robust.diagnostics["worst_case_return"] == pytest.approx(
        robust.expected_return - robust.volatility / 2
    )
    penalized = po.mean_variance(diagonal, "utility", l2=1)
    assert penalized.weights.var() < nominal.weights.var()


def test_cvar_fractional_tail_and_feasible_minimum():
    scenarios = pd.DataFrame({"A": [-0.4, -0.2, 0.0, 0.1, 0.2], "B": [0.1, 0.15, 0.02, -0.2, -0.4]})
    # Tail contains the worst loss plus half the second worst.
    one = po.minimum_cvar(scenarios[["A"]], confidence=0.7)
    assert one.diagnostics["cvar"] == pytest.approx((0.4 + 0.5 * 0.2) / 1.5)
    optimal = po.minimum_cvar(scenarios, confidence=0.7, periods_per_year=1, target_return=-0.062)
    w = np.linspace(0, 1, 10001)
    outcomes = scenarios.to_numpy() @ np.vstack([w, 1 - w])
    loss = np.sort(-outcomes, axis=0)
    expected = ((loss[-1] + 0.5 * loss[-2]) / 1.5)[outcomes.mean(axis=0) >= -0.062]
    assert optimal.diagnostics["cvar"] <= expected.min() + 1e-7
    assert optimal.expected_return >= -0.062 - 1e-7


def test_scenario_utility_matches_grid():
    scenarios = pd.DataFrame({"A": [0.2, -0.1, 0.1, -0.03], "B": [0, 0.02, 0, 0.03]})
    optimum = po.scenario_utility(scenarios, risk_aversion=5)
    w = np.linspace(0, 1, 5001)
    grid = scenarios.to_numpy() @ np.vstack([w, 1 - w])
    value = np.exp(-5 * (scenarios @ optimum.weights)).mean()
    assert value <= np.exp(-5 * grid).mean(axis=0).min() + 1e-8


def test_no_silent_fallback(diagonal):
    with pytest.raises(po.OptimizationError, match="infeasible"):
        po.mean_variance(diagonal, target_return=0.2)
    with pytest.raises(po.OptimizationError, match="positive"):
        po.mean_variance(diagonal, "max_sharpe", risk_free_rate=0.2)
    for limits in [
        po.Constraints(upper=0.30),
        po.Constraints(max_gross=0.8),
        po.Constraints(max_turnover=0.1),
        po.Constraints(max_tracking_error=0.1),
        po.Constraints(exposures=(po.Exposure({"Z": 1}, upper=1),)),
        po.Constraints(exposures=(po.Exposure({"A": 1}),)),
    ]:
        with pytest.raises(ValueError):
            po.mean_variance(diagonal, constraints=limits)
    with pytest.raises(ValueError):
        po.Exposure.group(["A", "A"], lower=0.1)
    with pytest.raises(ValueError):
        po.mean_variance(diagonal, "max_sharpe", l2=1)
    with pytest.raises(ValueError):
        po.mean_variance(diagonal, "utility", risk_aversion=0)
    with pytest.raises(ValueError):
        po.mean_variance(diagonal, "unrecognized")
    with pytest.raises(ValueError):
        po.minimum_cvar(pd.DataFrame(), confidence=1)


def test_sharpe_rejects_unbounded_ratio_but_accepts_duplicates():
    names = ["Cash", "Fund"]
    mu = pd.Series([0.05, 0.09], index=names)
    risky = po.Moments(mu, pd.DataFrame(np.diag([0.0, 0.01]), index=names, columns=names))
    with pytest.raises(po.OptimizationError, match="zero risk"):
        po.mean_variance(risky, "max_sharpe", risk_free_rate=0.02)
    # A binding cap excludes the riskless corner.
    bounded = po.mean_variance(
        risky, "max_sharpe", risk_free_rate=0.02, constraints=po.Constraints(upper=0.8)
    )
    np.testing.assert_allclose(bounded.weights, [0.8, 0.2], atol=1e-6)
    identical = po.Moments(mu, pd.DataFrame(0.01, index=names, columns=names))
    result = po.mean_variance(identical, "max_sharpe")
    np.testing.assert_allclose(result.weights, [0, 1], atol=1e-6)


@pytest.mark.parametrize("scale", [1e-8, 1e-4, 1, 100])
def test_low_variance_scale_invariance(scale):
    labels = ["low", "high"]
    m = po.Moments(
        pd.Series([0.05, 0.09], index=labels),
        pd.DataFrame(np.diag([1e-4, 1]) * scale, index=labels, columns=labels),
    )
    result = po.mean_variance(m)
    np.testing.assert_allclose(result.weights, [10000 / 10001, 1 / 10001], atol=1e-6)
