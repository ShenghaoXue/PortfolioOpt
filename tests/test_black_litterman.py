import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po


def test_no_views_reverse_optimization(diagonal):
    market = pd.Series({"B": 0.6, "A": 0.15, "C": 0.25})
    bl = po.black_litterman(diagonal, market, risk_free_rate=0.02, risk_aversion=4, tau=0.1)
    np.testing.assert_allclose(bl.prior, 0.02 + 4 * diagonal.covariance @ market)
    np.testing.assert_allclose(bl.posterior.expected_returns, bl.prior)
    np.testing.assert_allclose(bl.predictive.covariance, 1.1 * diagonal.covariance)
    np.testing.assert_allclose(bl.allocate().weights, market.reindex(diagonal.assets), atol=2e-7)
    assert bl.pick_matrix.shape == (0, 3)
    assert (
        bl.allocate(
            predictive=True,
            constraints=po.Constraints(
                asset_classes={"A": "Stocks", "B": "Bonds", "C": "Stocks"},
                class_bounds={"Bonds": {"upper": 0.5}},
            ),
        ).weights.max()
        <= 0.5000001
    )


@pytest.mark.parametrize("confidence", [0, 0.05, 0.5, 0.99, 1])
def test_single_view_interpolates_exactly(diagonal, confidence):
    prior = diagonal.expected_returns
    view = po.View.relative("A", "B", 0.02, confidence)
    bl = po.black_litterman(diagonal, prior=prior, views={"spread": view}, tau=0.25)
    posterior = bl.posterior.expected_returns
    assert posterior.A - posterior.B == pytest.approx(
        (1 - confidence) * (prior.A - prior.B) + confidence * 0.02
    )
    assert posterior.C == pytest.approx(prior.C)
    assert (bl.mean_covariance.to_numpy().diagonal() >= 0).all()
    assert len(bl.view_returns) == int(confidence > 0)


def test_multiple_correlated_views_match_precision_form(history):
    fitted = po.estimate(history, method="sample")
    view_names = ["first", "second"]
    error = np.array([[0.005, 0.002], [0.002, 0.003]])
    omega = pd.DataFrame(error, index=view_names, columns=view_names)
    views = {
        "first": po.View.absolute("Growth", 0.07),
        "second": po.View({"Gold": 1, "Credit": -0.4, "Growth": -0.6}, 0.025),
    }
    tau = 0.12
    result = po.black_litterman(
        fitted, views=views, prior=fitted.expected_returns, tau=tau, omega=omega.iloc[::-1, ::-1]
    )
    p = np.array([[1, 0, 0, 0], [-0.6, 0, -0.4, 1]])
    precision = np.linalg.inv(tau * fitted.covariance.to_numpy())
    view_precision = np.linalg.inv(error)
    posterior = np.linalg.inv(precision + p.T @ view_precision @ p)
    expected = posterior @ (
        precision @ fitted.expected_returns.to_numpy()
        + p.T @ view_precision @ np.array([0.07, 0.025])
    )
    np.testing.assert_allclose(result.posterior.expected_returns, expected, atol=1e-12)
    np.testing.assert_allclose(result.mean_covariance, posterior, atol=1e-12)
    np.testing.assert_allclose(result.predictive.covariance, fitted.covariance + posterior)
    np.testing.assert_allclose(result.pick_matrix, p)


def test_consistent_and_inconsistent_hard_constraints(diagonal):
    v = po.View.absolute("C", 0.18, 1)
    views = {"one": v, "two": v}
    result = po.black_litterman(diagonal, prior=diagonal.expected_returns, views=views)
    assert result.posterior.expected_returns.C == pytest.approx(0.18)
    assert result.mean_covariance.loc["C", "C"] == pytest.approx(0, abs=1e-14)
    views["two"] = po.View.absolute("C", 0.17, 1)
    with pytest.raises(ValueError, match="inconsistent"):
        po.black_litterman(diagonal, prior=diagonal.expected_returns, views=views)


def test_bad_inputs(diagonal):
    market = {"A": 0.2, "B": 0.4, "C": 0.4}
    with pytest.raises(ValueError):
        po.black_litterman(diagonal)
    with pytest.raises(ValueError):
        po.black_litterman(diagonal, market, prior=diagonal.expected_returns)
    with pytest.raises(ValueError):
        po.black_litterman(diagonal, market, tau=0)
    with pytest.raises(ValueError):
        po.View.relative("A", "A", 0.03)
    for view in [po.View.absolute("D", 0), po.View.absolute("A", 0, 1.1), po.View({"A": 0}, 0)]:
        with pytest.raises(ValueError):
            po.black_litterman(diagonal, market, {"bad": view})
    with pytest.raises(ValueError):
        po.black_litterman(
            diagonal,
            market,
            {"v": po.View.absolute("A", 0.1, 0.3)},
            omega=pd.DataFrame([[0.01]], index=["v"], columns=["v"]),
        )
