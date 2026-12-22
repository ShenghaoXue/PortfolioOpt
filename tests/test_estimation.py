from typing import get_args

import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import ledoit_wolf, oas

import portfolio_opt as po


def test_prices_and_sample():
    frame = pd.DataFrame({"Debt": [1.0, 1.2, 1.5], "Equity": [2.0, 2.0, 1.0]})
    returns = po.returns_from_prices(frame)
    np.testing.assert_allclose(returns, [[0.2, 0], [0.25, -0.5]])
    forecast = po.estimate(returns, method="sample", periods_per_year=12)
    np.testing.assert_allclose(forecast.expected_returns, [0.225 * 12, -3])
    np.testing.assert_allclose(forecast.covariance, returns.cov() * 12)


@pytest.mark.parametrize("method,reference", [("ledoit_wolf", ledoit_wolf), ("oas", oas)])
def test_shrinkage(history, method, reference):
    fitted = po.estimate(history, method=method)
    covariance, intensity = reference(history.to_numpy())
    np.testing.assert_allclose(fitted.covariance, covariance * 252)
    assert fitted.covariance_method == method
    assert fitted.shrinkage_intensity == pytest.approx(intensity)
    if method == "ledoit_wolf":
        pd.testing.assert_frame_equal(po.estimate(history).covariance, fitted.covariance)


def test_diagonal_shrinkage(history):
    diagonal = po.estimate(history, method="diagonal", shrinkage=0.05)
    sample = history.cov().to_numpy() * 252
    desired = 0.95 * sample + 0.05 * np.diag(np.diag(sample))
    np.testing.assert_allclose(diagonal.covariance, desired)
    assert diagonal.shrinkage_intensity == 0.05


def test_ewma_matches_weighted_covariance(history):
    a = po.estimate(history, method="ewma", half_life=20, periods_per_year=1)
    mass = 2 ** (np.arange(len(history)) / 20)
    np.testing.assert_allclose(a.expected_returns, np.average(history, axis=0, weights=mass))
    np.testing.assert_allclose(a.covariance, np.cov(history.T, aweights=mass, ddof=1))


def test_alignment_and_ownership(diagonal):
    mean = diagonal.expected_returns.copy()
    covariance = diagonal.covariance.loc[list("CBA"), list("BCA")].copy()
    check = po.Moments(mean, covariance)
    mean.iloc[0] = 100
    covariance.iloc[0, 1] = 100
    pd.testing.assert_series_equal(check.expected_returns, diagonal.expected_returns)
    pd.testing.assert_frame_equal(check.covariance, diagonal.covariance)
    value = po.evaluate(check, {"B": 0.3, "C": 0.5, "A": 0.2})
    assert value.expected_return == pytest.approx(0.097)
    assert value.volatility == pytest.approx(np.linalg.norm([0.02, 0.06, 0.15]))
    assert value.risk_contributions.sum() == pytest.approx(1)
    assert value.sharpe(0.02) == pytest.approx((0.097 - 0.02) / value.volatility)


@pytest.mark.parametrize("value", [0, -0.01, np.inf])
def test_invalid_prices(value):
    with pytest.raises(ValueError):
        po.returns_from_prices(pd.DataFrame({"A": [1.0, value, 3.0]}))


@pytest.mark.parametrize("method", get_args(po.CovarianceMethod))
def test_single_asset(history, method):
    m = po.estimate(history[["Gold"]], method=method)
    for strategy in [
        po.risk_parity,
        po.hierarchical_risk_parity,
        po.mean_variance,
        po.equal_weight,
    ]:
        assert strategy(m).weights.iloc[0] == pytest.approx(1)


def test_reject_ambiguous_or_invalid_data(history, diagonal):
    for frame in [
        history.iloc[::-1],
        history.iloc[:1],
        history.rename(columns={"Gold": "Growth"}),
        pd.concat([history.iloc[:1], history]),
        history.assign(bad="1.2"),
        history.assign(bad=True),
        history.assign(bad=complex(1, 2)),
        history.assign(bad=np.inf),
        history.assign(bad=np.nan),
    ]:
        with pytest.raises(ValueError):
            po.estimate(frame)
    for bad in [
        {"periods_per_year": 0},
        {"method": "oops"},
        {"method": "ewma", "half_life": 0.001},
        {"method": "diagonal", "shrinkage": 1.1},
    ]:
        with pytest.raises(ValueError):
            po.estimate(history, **bad)
    for invalid in [
        pd.DataFrame(np.eye(3)),
        diagonal.covariance * -1,
        diagonal.covariance.assign(C=0.5),
    ]:
        with pytest.raises(ValueError):
            po.Moments(diagonal.expected_returns, invalid)
    with pytest.raises(ValueError, match="sum"):
        po.evaluate(diagonal, {"A": 0, "B": 0, "C": 0})
    with pytest.raises(ValueError, match="labels"):
        po.evaluate(diagonal, {"A": 1, "B": 0, "D": 0})


def test_prices_observed_moves_only():
    prices = pd.DataFrame({"A": [100, 102, None, 91.8, 91.8], "B": [None, None, 1, 1, 1.01]})
    np.testing.assert_allclose(
        po.returns_from_prices(prices), [[0.02, np.nan], [np.nan, np.nan], [-0.10, 0], [0, 0.01]]
    )
