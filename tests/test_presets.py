"""Independent formula checks for all 18 paired notebook paths."""

import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po

CLASSES = {
    "Growth": "Mainland Equities",
    "Value": "Mainland Equities",
    "Credit": "Bonds",
    "Gold": "Hong Kong Equities",
}


def _risk(frame, method):
    if method == "inverse_volatility":
        return frame.std()
    if method == "inverse_downside_volatility":
        return (frame.clip(upper=0).pow(2).mean()) ** 0.5
    if method == "CVaR":
        return frame.where(frame <= frame.quantile(0.05)).mean().abs()
    wealth = (1 + frame).cumprod()
    return (wealth / wealth.cummax() - 1).min().abs()


def _expected_budget(method, frame, v):
    n = frame.shape[1]
    if method.startswith("RP_"):
        weights = {
            "equal": [0.25] * 4,
            "15_80_05": [0.075, 0.075, 0.8, 0.05],
            "07_90_03": [0.035, 0.035, 0.9, 0.03],
        }[method.split("_", 2)[-1]]
        return np.array(weights) @ (v**2)
    cagr = (1 + frame).prod() ** (252 / len(frame)) - 1
    sharpe = cagr / (frame.std() * np.sqrt(252))
    if method == "ARP_STD":
        raw = sharpe.clip(lower=0).to_numpy()
        raw = raw / raw.sum() if raw.sum() > 0 else np.ones(n) / n
        # Independent finite active set projection, enumerating saturated
        # lower / upper coordinates on this four-dimensional example.
        from itertools import product

        candidates = []
        for flags in product([-1, 0, 1], repeat=n):
            state = np.array(flags)
            free = state == 0
            if not free.any():
                continue
            b = np.where(state == 1, 0.8, 0.05)
            b[free] = raw[free] + (1 - b[~free].sum() - raw[free].sum()) / free.sum()
            if b.min() >= 0.05 - 1e-12 and b.max() <= 0.8 + 1e-12:
                candidates.append(b)
        return min(candidates, key=lambda b: np.linalg.norm(b - raw))
    scores = {
        "volatility_rank": frame.std(),
        "upside_volatility_rank": frame.where(frame > 0).std().fillna(0),
        "momentum_rank": (1 + frame).prod() - 1,
        "sharpe_rank": sharpe,
        "calmar_rank": cagr / _risk(frame, "MDDN"),
        "VaR_rank": -frame.quantile(0.05),
    }[method]
    ranks = scores.rank(ascending=True, method="average")
    return ranks / ranks.sum()


@pytest.mark.parametrize("method", po.NOTEBOOK_METHODS)
@pytest.mark.parametrize("pca", [False, True])
def test_pair(history, method, pca):
    data = history.iloc[-100:]
    result = po.notebook_allocation(
        data, method, pca=pca, asset_classes=CLASSES, signal_lookback=43, covariance_lookback=70
    )
    assert result.weights.min() >= 0
    assert result.weights.sum() == pytest.approx(1.0)
    d = result.diagnostics
    if method == "equal_weight":
        np.testing.assert_allclose(result.weights, 0.25)
        if not pca:
            return
    v = d["loadings"].to_numpy() if pca else np.eye(4)
    if pca:
        np.testing.assert_allclose(v.T @ v, np.eye(4), atol=1e-12)
        assert (v[np.argmax(abs(v), axis=0), np.arange(4)] > 0).all()
        eigenvalues = v.T @ data.corr().to_numpy() @ v
        np.testing.assert_allclose(eigenvalues, np.diag(eigenvalues.diagonal()), atol=1e-11)
    frame = pd.DataFrame(data.to_numpy() @ v)
    signal = frame.iloc[-43:]
    sample = frame.iloc[-70:]
    exposures = result.weights.to_numpy() @ v
    if method in ("CVaR", "MDDN", "inverse_volatility", "inverse_downside_volatility"):
        risk = _risk(signal, method).clip(lower=1e-12)
        if not pca:
            np.testing.assert_allclose(result.weights, (1 / risk) / (1 / risk).sum())
        parts = np.abs(exposures) * risk.to_numpy()
        budget = np.full(len(parts), 0.25)
    else:
        if method.startswith("RP_DSTD"):
            portfolio = sample.to_numpy() @ exposures
            parts = exposures * (sample.to_numpy().T @ np.minimum(portfolio, 0) / len(sample))
        else:
            cov = sample.cov().to_numpy() * 252
            parts = exposures @ (0.95 * cov + 0.05 * np.diag(cov.diagonal())) * exposures
        if method != "equal_weight":
            budget = _expected_budget(method, signal, v)
    prefix = "factor_" if pca else ""
    np.testing.assert_allclose(d[prefix + "risk_shares"], parts / parts.sum(), atol=1e-9)
    assert d["denominator"] == pytest.approx(parts.sum())
    if method != "equal_weight":
        np.testing.assert_allclose(d[prefix + "budgets"], budget, atol=1e-10)
        assert d["max_budget_error"] == pytest.approx(
            np.max(abs(parts / parts.sum() - budget)), abs=1e-10
        )


def test_average_ties_and_reciprocal_floor():
    x = pd.DataFrame({"a": [0.01, -0.02, 0.03], "b": [0.01, -0.02, 0.03], "c": [0.02, -0.04, 0.06]})
    np.testing.assert_allclose(po.rank_budget(x, "volatility_rank"), [0.25, 0.25, 0.5])
    np.testing.assert_allclose(po.rank_budget(x, "VaR_rank"), [0.25, 0.25, 0.5])
    x["c"] = 0
    for method in ("CVaR", "MDDN", "inverse_volatility", "inverse_downside_volatility"):
        w = po.inverse_risk(x, method).weights
        assert w.c > 1 - 1e-8
        assert w.a == pytest.approx(w.b)
        assert w.a > 0


def test_pca_both_losses_and_direct_budgets_against_grid(history):
    x = history.iloc[:100, :2]
    cap = po.Constraints(
        asset_classes={"Growth": "Equity", "Value": "Bonds"}, class_bounds={"Bonds": {"upper": 0.8}}
    )
    target = {"PC1": 0.1, "PC2": 0.9}
    for mode in ("shares", "amounts"):
        result = po.pca_risk_parity(x, fit=mode, factor_budgets=target, constraints=cap)
        v = result.diagnostics["loadings"].to_numpy()
        c = np.cov((x.to_numpy() @ v).T)
        c = 0.95 * c + 0.05 * np.diag(c.diagonal())

        def loss(weights, v=v, c=c, mode=mode):
            z = weights @ v
            parts = (z @ c) * z
            total = parts.sum(axis=-1)
            error = np.linalg.norm(parts / total[..., None] - np.array([0.1, 0.9]), axis=-1)
            return np.sqrt(total) * error if mode == "amounts" else error**2

        grid = np.linspace(0, 0.8, 100001)
        losses = loss(np.column_stack([1 - grid, grid]))
        assert loss(result.weights.to_numpy()) <= losses.min() + 1e-9
        assert result.weights.Value <= 0.8 + 1e-7


def test_all_36_as_replayable_pipelines(history, tmp_path):
    x = history.iloc[:81]
    pipes = [po.notebook_pipeline(m, pca=pca) for m in po.NOTEBOOK_METHODS for pca in [False, True]]
    assert len(pipes) == 36
    study = po.Experiment(
        "paired",
        pipes,
        returns=x,
        rebalance="daily",
        training=po.Rolling(80),
        asset_classes=CLASSES,
        output_dir=tmp_path,
    )
    config = study.to_config()
    reloaded = po.from_config(config, returns=x)
    assert reloaded.to_config() == config
    result = reloaded.run(save=False)
    assert len(result.performance) == 37
    for p in pipes:
        method = p.name.removesuffix("_pca")
        expected = po.notebook_allocation(
            x.iloc[:-1], method, pca=p.name.endswith("_pca"), asset_classes=CLASSES
        )
        actual = result.strategies[p.name]
        np.testing.assert_allclose(actual.targets.iloc[0][x.columns], expected.weights, atol=1e-9)
