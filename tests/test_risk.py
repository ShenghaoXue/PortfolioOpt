import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po


def test_diagonal_budgets_and_zero_assets(diagonal):
    a = po.risk_parity(diagonal)
    np.testing.assert_allclose(a.weights, po.inverse_volatility(diagonal).weights, atol=1e-9)
    np.testing.assert_allclose(a.risk_contributions, 1 / 3, atol=1e-9)
    budgets = {"C": 0, "B": 0.8, "A": 0.2}
    b = po.risk_parity(diagonal, budgets)
    np.testing.assert_allclose(b.weights, [0.5, 0.5, 0], atol=1e-9)
    np.testing.assert_allclose(b.risk_contributions, [0.2, 0.8, 0], atol=1e-9)
    capped = po.risk_parity(
        diagonal,
        budgets,
        constraints=po.Constraints(
            asset_classes={"A": "Bonds", "B": "Equity", "C": "Equity"},
            class_bounds={"Bonds": {"upper": 0.3}},
        ),
    )
    np.testing.assert_allclose(capped.weights, [0.3, 0.7, 0], atol=2e-6)
    assert capped.diagnostics["max_budget_error"] > 0.1


@pytest.mark.parametrize("size", [2, 5, 10, 25, 60])
def test_parity_general_covariances(size):
    rng = np.random.default_rng(size)
    z = rng.normal(size=(size + 2, size))
    vols = np.geomspace(0.01, 1.0, size)
    data = pd.DataFrame(z * vols, columns=[f"asset{i}" for i in range(size)])
    m = po.estimate(data, method="sample")
    budget = pd.Series(rng.dirichlet(np.ones(size)), index=m.assets)
    w = po.risk_parity(m, budget).weights
    marginal = m.covariance @ w
    np.testing.assert_allclose(w * marginal / (w @ marginal), budget, atol=1e-8)
    assert w.min() > 0
    reordered = po.risk_parity(po.estimate(data.iloc[:, ::-1], method="sample"), budget).weights
    np.testing.assert_allclose(w, reordered.reindex(w.index), atol=1e-9)


@pytest.mark.parametrize("measure", ["downside", "fourth_moment"])
def test_scenario_attribution_from_finite_differences(history, measure):
    b = pd.Series([0.1, 0.45, 0.05, 0.40], index=history.columns)
    result = po.scenario_risk_parity(history, b, measure=measure)
    x = history.to_numpy()
    w = result.weights.to_numpy()

    def risk(z):
        r = x @ z
        if measure == "downside":
            return np.mean(np.minimum(r, 0) ** 2) ** 0.5
        return np.mean((r - r.mean()) ** 4) ** 0.25

    h = 1e-6
    gradient = np.array([(risk(w + h * e) - risk(w - h * e)) / (2 * h) for e in np.eye(len(w))])
    np.testing.assert_allclose(w * gradient / risk(w), b, atol=1e-8)
    np.testing.assert_allclose(result.diagnostics["risk_shares"], b, atol=1e-8)


def test_hrp_on_diagonal_and_duplicate_series(diagonal):
    # In a diagonal covariance, the recursive variance splits telescope.
    inverse_variance = 1 / np.array([0.01, 0.04, 0.09])
    result = po.hierarchical_risk_parity(diagonal)
    np.testing.assert_allclose(result.weights, inverse_variance / inverse_variance.sum())
    duplicated = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0]})
    singular = po.estimate(duplicated, method="sample")
    np.testing.assert_allclose(po.hierarchical_risk_parity(singular).weights, [0.5, 0.5])


def test_hrp_two_cluster_example():
    # The left pair has variance .95 and the right pair has variance 3.6.
    names = list("ABCD")
    cov = pd.DataFrame(
        [[1, 0.9, 0, 0], [0.9, 1, 0, 0], [0, 0, 4, 3.2], [0, 0, 3.2, 4]], index=names, columns=names
    )
    moments = po.Moments(pd.Series(0.0, index=names), cov)
    result = po.hierarchical_risk_parity(moments)
    expected = np.array([3.6, 3.6, 0.95, 0.95]) / (2 * 4.55)
    np.testing.assert_allclose(result.weights, expected, atol=1e-10)


def test_hrp_profile_distance_selects_ac():
    names = list("ABCD")
    cov = pd.DataFrame(
        [
            [1, -0.29, 0.16, -0.36],
            [-0.29, 1, 0.17, -0.51],
            [0.16, 0.17, 1, 0.08],
            [-0.36, -0.51, 0.08, 1],
        ],
        index=names,
        columns=names,
    )
    result = po.hierarchical_risk_parity(po.Moments(pd.Series(0.0, index=names), cov))
    assert set(result.diagnostics["linkage"][0, :2]) == {0, 2}
    np.testing.assert_allclose(
        result.weights, [0.14848485, 0.35151515, 0.14848485, 0.35151515], atol=1e-8
    )


def test_pca_map_risk_and_bounds(history):
    budget = pd.Series([0.15, 0.35, 0.35, 0.15], index=history.columns)
    limits = po.Constraints(
        asset_classes={
            "Growth": "Equity",
            "Value": "Equity",
            "Credit": "Bonds",
            "Gold": "Commodity",
        },
        class_bounds={"Equity": {"upper": 0.35}},
    )
    result = po.pca_risk_parity(history, budget, constraints=limits)
    assert result.weights.iloc[:2].sum() <= 0.35 + 1e-8
    assert result.weights.min() >= -1e-8
    v = result.diagnostics["loadings"].to_numpy()
    np.testing.assert_allclose(v.T @ v, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(budget.to_numpy() @ (v**2), result.diagnostics["factor_budgets"])
    factors = history.to_numpy() @ v
    c = np.cov(factors.T)
    c = 0.95 * c + 0.05 * np.diag(c.diagonal())
    exposures = result.weights.to_numpy() @ v
    contributions = exposures * (c @ exposures)
    np.testing.assert_allclose(
        contributions / contributions.sum(), result.diagnostics["factor_risk_shares"]
    )
    gap = abs(result.diagnostics["factor_risk_shares"] - result.diagnostics["factor_budgets"]).max()
    assert result.diagnostics["max_budget_error"] == pytest.approx(gap)


def test_reject_undefined_risk(history, diagonal):
    with pytest.raises(ValueError, match="budgets"):
        po.risk_parity(diagonal, {"A": 0.1, "B": 0.2, "C": 0.3})
    with pytest.raises(ValueError):
        po.scenario_risk_parity(history.abs())
    with pytest.raises(ValueError):
        po.scenario_risk_parity(history, measure="variance")
    with pytest.raises(ValueError):
        po.pca_risk_parity(history.iloc[:3])
    with pytest.raises(ValueError):
        po.pca_risk_parity(history.assign(copy=history.Gold))
    with pytest.raises(TypeError):
        po.pca_risk_parity(history, max_weight=0.20)
    constant = po.estimate(history.assign(Cash=0), method="sample")
    for strategy in [po.risk_parity, po.inverse_volatility, po.hierarchical_risk_parity]:
        with pytest.raises(ValueError):
            strategy(constant)
    with pytest.raises(TypeError):
        po.hierarchical_risk_parity(diagonal, distance="invalid")
    with pytest.raises(TypeError):
        po.hierarchical_risk_parity(diagonal, linkage_method="invalid")


def test_riskless_positive_combination():
    perfect_hedge = pd.DataFrame({"A": [-1.0, 0.0, 1.0], "B": [1.0, 0.0, -1.0]})
    with pytest.raises(po.OptimizationError):
        po.risk_parity(po.estimate(perfect_hedge, method="sample"))
