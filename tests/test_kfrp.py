import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po
from portfolio_opt.factors import _kurtosis_loss


@pytest.fixture
def loadings(history):
    return pd.DataFrame(
        [[1, 0.1], [0.9, -0.2], [0.25, 0.8], [-0.1, 1.1]],
        index=history.columns,
        columns=["Equity", "Rates"],
    )


def test_factor_contributions_against_cokurtosis(history, loadings):
    # Fix the weights so the residual is nonzero. Reconstruct equation 14
    # independently from the full co-kurtosis matrix for this small panel.
    result = po.kurtosis_factor_risk_parity(
        history,
        loadings.iloc[::-1],
        {"Rates": 0.65, "Equity": 0.35},
        max_weight=0.25,
        periods_per_year=12,
    )
    d = result.diagnostics
    pd.testing.assert_frame_equal(d["loadings"], loadings)
    np.testing.assert_allclose(result.weights, 0.25)
    w = result.weights.to_numpy()
    x = (history - history.mean()).to_numpy()
    pairs = np.array([np.kron(row, row) for row in x])
    psi = pairs.T @ pairs / len(x)
    ww = np.kron(w, w)
    risk = (ww @ psi @ ww) ** 0.25
    eye = np.eye(len(w))
    gradient = (np.kron(eye, w) + np.kron(w, eye)) @ psi @ ww / (2 * risk**3)
    a = loadings.to_numpy()
    inverse = np.linalg.pinv(a)
    contributions = (a.T @ w) * (inverse @ gradient)
    residual = w @ (eye - a @ inverse) @ gradient
    assert abs(residual / risk) > 0.01
    assert d["risk_measure"] == "fourth_moment"
    assert d["total_risk"] == pytest.approx(risk)
    np.testing.assert_allclose(d["risk_shares"], w * gradient / risk)
    np.testing.assert_allclose(d["factor_exposures"], a.T @ w)
    np.testing.assert_allclose(d["factor_budgets"], [0.35, 0.65])
    np.testing.assert_allclose(d["factor_risk_contributions"], contributions)
    np.testing.assert_allclose(d["factor_risk_shares"], contributions / risk)
    assert d["idiosyncratic_risk"] == pytest.approx(residual)
    assert d["idiosyncratic_risk_share"] == pytest.approx(residual / risk)
    gap = np.max(np.abs(contributions / risk - [0.35, 0.65]))
    assert d["max_budget_error"] == pytest.approx(gap)
    sample = po.estimate(history, method="sample", periods_per_year=12)
    reference = po.evaluate(sample, result.weights)
    assert result.volatility == pytest.approx(reference.volatility)
    assert result.expected_return == pytest.approx(reference.expected_return)
    np.testing.assert_allclose(result.risk_contributions, reference.risk_contributions)


def test_analytic_objective_gradient(history, loadings):
    x = (history - history.mean()).to_numpy()
    w = np.array([0.17, 0.53, -0.1, 0.4])
    a = loadings.to_numpy()
    inverse = np.linalg.pinv(a)
    budget = np.array([0.3, 0.7])
    value, gradient = _kurtosis_loss(w, x, a, inverse, budget)

    def objective(z):
        p = x @ z
        marginal = np.mean(x * (p**3)[:, None], axis=0) / np.mean(p**4)
        return np.sum(((a.T @ z) * (inverse @ marginal) - budget) ** 2)

    step = 1e-6
    diff = [(objective(w + e) - objective(w - e)) / (2 * step) for e in step * np.eye(len(w))]
    assert value == pytest.approx(objective(w))
    np.testing.assert_allclose(gradient, diff, atol=1e-9)
    assert abs(w @ gradient) < 1e-12


def test_identity_reduces_to_asset_krp(history):
    data = history * [0.001, 0.1, 0.5, 1.0]
    eye = pd.DataFrame(np.eye(4), index=data.columns, columns=data.columns)
    for budget in [None, {"Value": 0.4, "Credit": 0.25, "Growth": 0.35, "Gold": 0}]:
        asset = po.scenario_risk_parity(data, budget, measure="fourth_moment")
        factor = po.kurtosis_factor_risk_parity(data, eye, budget)
        np.testing.assert_allclose(factor.weights, asset.weights, atol=1e-10)
        d = factor.diagnostics
        np.testing.assert_allclose(d["factor_risk_shares"], asset.diagnostics["risk_shares"])
        assert abs(d["idiosyncratic_risk_share"]) < 1e-12
        assert d["max_budget_error"] < 1e-9


def test_factor_units_order_and_return_location(history, loadings):
    budget = {"Rates": 0.65, "Equity": 0.35}
    fit = po.kurtosis_factor_risk_parity(history, loadings, budget)
    shifted = (history * 100 + [0.5, 0.3, -1, 0.8]).iloc[:, ::-1]
    scaled = (loadings * [-1e-10, 1e9]).iloc[:, ::-1]
    other = po.kurtosis_factor_risk_parity(shifted, scaled, budget)
    np.testing.assert_allclose(fit.weights, other.weights[history.columns], atol=1e-9)
    assert other.diagnostics["total_risk"] == pytest.approx(100 * fit.diagnostics["total_risk"])
    assert other.diagnostics["max_budget_error"] < 1e-9
    pd.testing.assert_index_equal(other.diagnostics["factor_risk_shares"].index, scaled.columns)


def test_fit_factor_returns_with_intercepts(history, loadings):
    factors = history.iloc[:, :2].set_axis(loadings.columns, axis=1).add([0.04, -0.03])
    data = factors @ loadings.T + 0.05 * history + [0, 0.05, 0.08, -0.09]
    model = po.kurtosis_factor_risk_parity(data, factor_returns=factors)
    design = np.column_stack((np.ones(len(data)), factors))
    beta = np.linalg.lstsq(design, data, rcond=None)[0][1:].T
    direct = po.kurtosis_factor_risk_parity(
        data, pd.DataFrame(beta, history.columns, factors.columns)
    )
    np.testing.assert_allclose(model.diagnostics["loadings"], beta, atol=1e-13)
    np.testing.assert_allclose(model.weights, direct.weights, atol=1e-8)
    rescaled = po.kurtosis_factor_risk_parity(data, factor_returns=factors * [1e-9, -1e9])
    np.testing.assert_allclose(rescaled.weights, direct.weights, atol=1e-8)


def test_pca_basis_truncation_and_backtest(history):
    full = po.kurtosis_factor_risk_parity(history)
    d = full.diagnostics
    pd.testing.assert_frame_equal(
        d["loadings"], po.pca_risk_parity(history).diagnostics["loadings"]
    )
    np.testing.assert_allclose(d["factor_budgets"], 0.25)
    assert abs(d["idiosyncratic_risk_share"]) < 1e-12

    def strategy(window):
        return po.kurtosis_factor_risk_parity(
            window, budgets={"PC2": 0.4, "PC1": 0.6}, n_components=2, max_weight=0.4
        )

    fit = strategy(history.iloc[:100])
    basis = fit.diagnostics["loadings"]
    assert list(basis.columns) == ["PC1", "PC2"]
    np.testing.assert_allclose(
        basis, po.pca_risk_parity(history.iloc[:100]).diagnostics["loadings"].iloc[:, :2]
    )
    np.testing.assert_allclose(fit.diagnostics["factor_budgets"], [0.6, 0.4])
    run = po.walk_forward(history, strategy, lookback=100, rebalance=50)
    np.testing.assert_allclose(run.targets.iloc[0], fit.weights, atol=1e-10)
    np.testing.assert_allclose(run.targets.sum(axis=1), 1)
    assert run.targets.min().min() >= 0
    assert run.targets.max().max() <= 0.4 + 1e-9
    # Truncated PCA only needs the retained directions to be identifiable.
    small = strategy(history.iloc[:3])
    assert small.diagnostics["loadings"].shape == (4, 2)


def test_short_limit_and_nonzero_budget_gap():
    data = pd.DataFrame([[1, 0], [0, -1], [-1, 0], [0, 1]], columns=["A", "B"])
    model = pd.DataFrame([[1, 1], [1, -1]], index=data.columns, columns=["Common", "Spread"])
    budget = {"Common": 0.1, "Spread": 0.9}
    long = po.kurtosis_factor_risk_parity(data, model, budget)
    signed = po.kurtosis_factor_risk_parity(data, model, budget, max_weight=1.3, max_short=0.3)
    np.testing.assert_allclose(np.sort(long.weights), [0, 1], atol=1e-9)
    np.testing.assert_allclose(np.sort(signed.weights), [-0.3, 1.3], atol=1e-9)
    assert 0 < signed.diagnostics["max_budget_error"] < long.diagnostics["max_budget_error"]


def test_short_solution_near_single_asset_portfolio():
    # A long-heavy local minimum competes with exact parity just past zero.
    data = pd.DataFrame([[1, 0], [0, 0.1], [-1, 0], [0, -0.1]], columns=["A", "B"])
    model = pd.DataFrame({"Spread": [-1.0, 0.5]}, index=data.columns)
    result = po.kurtosis_factor_risk_parity(data, model, max_short=0.3, max_weight=1.3)
    assert -0.1 < result.weights["A"] < 0
    assert result.diagnostics["max_budget_error"] < 1e-7


def test_signed_residual_is_not_clipped():
    data = pd.DataFrame([[1, 0], [0, -2], [-1, 0], [0, 2]], columns=["A", "B"])
    model = pd.DataFrame({"Market": [1, 2]}, index=data.columns)
    d = po.kurtosis_factor_risk_parity(data, model, max_weight=0.5).diagnostics
    assert d["idiosyncratic_risk_share"] < 0
    assert d["factor_risk_shares"].sum() + d["idiosyncratic_risk_share"] == pytest.approx(1)
    assert d["factor_risk_contributions"].sum() + d["idiosyncratic_risk"] == pytest.approx(
        d["total_risk"]
    )


def test_kfrp_rejects_invalid_models(history, loadings):
    factors = history.iloc[:, :2]
    for bad in [
        loadings.to_numpy(),
        loadings.iloc[:-1],
        loadings.iloc[:, :0],
        loadings.set_axis(["a", "a"], axis=1),
        loadings.set_axis(["A"] * 4),
        loadings.assign(extra=np.nan),
        loadings.assign(extra=0),
        loadings.assign(extra=loadings.Rates),
        loadings.astype(str),
    ]:
        with pytest.raises(ValueError):
            po.kurtosis_factor_risk_parity(history, bad)
    for kwargs in [
        {"loadings": loadings, "n_components": 1},
        {"factor_returns": factors, "loadings": loadings},
        {"factor_returns": factors.iloc[1:]},
        {"factor_returns": factors.assign(duplicate=factors.Growth)},
        {"factor_returns": factors.assign(intercept=1.0)},
        {"loadings": loadings, "budgets": {"Rates": 0.6, "Equity": 0.6}},
        {"loadings": loadings, "budgets": {"Rates": 1.1, "Equity": -0.1}},
        {"n_components": 2, "budgets": {"Growth": 0.5, "Value": 0.5}},
        {"n_components": 0},
        {"n_components": True},
        {"n_components": 5},
        {"max_weight": 0.24},
        {"max_weight": 1.1},
        {"max_short": -0.1},
        {"periods_per_year": 0},
    ]:
        with pytest.raises(ValueError):
            po.kurtosis_factor_risk_parity(history, **kwargs)
    with pytest.raises(ValueError, match="positive asset"):
        po.kurtosis_factor_risk_parity(history.assign(Gold=0.01), loadings)


@pytest.mark.parametrize("offset", [0, 0.03])
def test_hedged_portfolio_has_no_fourth_moment_shares(history, offset):
    hedge = pd.DataFrame({"A": history.Growth, "B": offset - history.Growth})
    with pytest.raises(po.OptimizationError, match="zero portfolio risk"):
        po.kurtosis_factor_risk_parity(hedge, n_components=1, max_weight=0.5)
