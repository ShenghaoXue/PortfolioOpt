"""Input-only checks and isolation of runtime failures."""

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po
from portfolio_opt import bayesian, dispatch


def _study(panel, *items, **kwargs):
    return po.Experiment(
        "audit", list(items), returns=panel, training=po.Rolling(5), rebalance="daily", **kwargs
    )


def _variance(**settings):
    return po.Pipeline("fit", po.MinimumVariance(), covariance=po.SampleCovariance(), **settings)


def test_later_shortfall_and_empty_class_skip_before_fit(history, monkeypatch):
    panel = history.iloc[:11, :3].copy()
    panel.iloc[7:, 2] = np.nan
    classes = {"Growth": "Equity", "Value": "Equity", "Credit": "Bonds"}
    p = _variance(min_assets=3)
    q = replace(
        p,
        name="class",
        min_assets=1,
        constraints=po.Constraints(class_bounds={"Bonds": {"lower": 0.2}}),
    )
    other = po.Pipeline("live", po.EqualWeight())
    study = _study(panel, p, q, other, asset_classes=classes)
    monkeypatch.setattr(dispatch, "_covariance", lambda *args: pytest.fail("unexpected fit"))
    with pytest.warns(UserWarning) as log:
        prepared = study.validate()
    assert len(log) == 3
    assert set(prepared.skipped) == {"fit", "class"}
    assert all(str(panel.index[7].date()) in value for value in prepared.skipped.values())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = study.run(save=False)
    assert result.strategies["fit"].status == result.strategies["class"].status == "skipped"
    assert result.strategies["live"].status == result.benchmark.status == "success"
    assert list(result.performance.index) == ["live", "benchmark/equal_weight"]
    pd.testing.assert_frame_equal(result.strategies["live"].fills, result.benchmark.fills)


def test_missing_label_and_unused_component_warn_once(history):
    p = _variance(constraints=po.Constraints(class_bounds={"Stock": {"lower": 0.3}}))
    study = _study(
        history.iloc[:10, :2],
        p,
        po.Pipeline("ok", po.EqualWeight(), mean=po.JamesStein()),
        asset_classes={"Growth": "Stock"},
    )
    with pytest.warns(UserWarning) as log:
        result = study.run(save=False)
    assert len(log) == 2
    assert any("Value" in str(w.message) for w in log)
    assert result.strategies["fit"].status == "skipped"
    assert result.strategies["ok"].status == "success"
    assert result.manifest["skipped_components"] == [
        dict(pipeline="ok", component="mean", reason="output not consumed")
    ]


@pytest.mark.parametrize(
    "bad",
    [
        po.Pipeline("bad", po.RiskParity(po.EqualBudget())),
        po.Pipeline("bad", po.MinimumCVaR()),
        po.Pipeline("bad", po.QuadraticUtility(), covariance=po.LedoitWolf()),
        po.Pipeline(
            "bad",
            po.EqualWeight(),
            constraints=po.Constraints(class_bounds={"Stocks": {"upper": 0.6}}),
        ),
        po.Pipeline(
            "bad",
            po.HierarchicalRiskParity(),
            covariance=po.SampleCovariance(),
            constraints=po.Constraints(max_turnover=0.2),
        ),
        po.Pipeline("bad", po.InverseRisk("CVaR"), constraints=po.Constraints(max_turnover=0.1)),
        po.Pipeline("bad", po.MinimumCVaR(), scenarios=po.Predictive()),
        po.Pipeline("bad", po.MaximumReturn(), mean=po.LedoitWolf()),
        po.Pipeline("bad", lambda x: x),
        po.Pipeline("bad", po.MaximumReturn(), mean=lambda x: x),
        po.Pipeline("bad", po.RiskParity(po.FactorBudget({"A": 1})), covariance=po.LedoitWolf()),
        po.Pipeline("bad", po.MinimumVariance(), forecast=po.BlackLitterman(prior={"A": 1})),
    ],
)
def test_closed_registry_and_incompatible_graphs(history, bad):
    with pytest.raises(ValueError):
        _study(history, bad).validate()


def test_budget_bounds_are_per_decision_and_persisted(tmp_path):
    frame = pd.DataFrame(
        np.random.default_rng(902).normal(0, 0.01, (27, 21)),
        index=pd.bdate_range("2025-01-01", periods=27),
        columns=[f"A{i}" for i in range(21)],
    )
    frame.iloc[:1, -2:] = np.nan
    frame.iloc[:2, -1] = np.nan
    p = po.notebook_pipeline("ARP_STD")
    q = po.notebook_pipeline("ARP_STD", name="free", lower=0, upper=0.06)
    r = po.notebook_pipeline("ARP_STD", name="skip", lower=0.06)
    study = po.Experiment(
        "arp",
        [p, q, r],
        returns=frame,
        training=po.Rolling(24),
        rebalance="daily",
        output_dir=tmp_path,
    )
    with pytest.warns(UserWarning):
        run = study.run()
    loaded = po.load_experiment(run.path)
    assert loaded.strategies["skip"].status == "skipped"
    d = loaded.strategies["ARP_STD"].diagnostics
    np.testing.assert_allclose(d.eligible_count, [19, 20, 21])
    np.testing.assert_allclose(d.budget_lower, [0.05, 0.05, 1 / 21])
    assert loaded.strategies["free"].config["allocation"]["budget"] == {
        "type": "active",
        "lower": 0,
        "upper": 0.06,
        "preset": "ARP_STD",
    }
    assert loaded.strategies["free"].diagnostics.budget_lower.eq(0).all()


def test_bayesian_no_preflight_size_cap_runtime_memory_is_local(history, monkeypatch, tmp_path):
    settings = po.Bayesian(model="student_t", draws=10**12, warmup=0, chains=2, seed=901)
    pipeline = po.Pipeline("posterior", po.MinimumVariance(), forecast=settings)
    study = _study(
        history.iloc[:10], pipeline, po.Pipeline("other", po.EqualWeight()), output_dir=tmp_path
    )
    calls = []

    def fail(data, annual, **kwargs):
        calls.append(kwargs)
        raise MemoryError("simulated allocation failure")

    monkeypatch.setattr(bayesian, "_fit_posterior", fail)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        study.validate()
    assert not calls
    with pytest.warns(RuntimeWarning, match="posterior failed at bayesian"):
        run = study.run()
    assert len(calls) == 1 and calls[0]["draws"] == 10**12
    record = run.manifest["runtime_failures"][0]
    assert record["check"] == "MemoryError" and record["component"] == "bayesian"
    assert record["date"] == str(history.index[4].date())
    assert run.strategies["posterior"].config["forecast"]["draws"] == 10**12
    assert run.strategies["other"].status == run.benchmark.status == "success"


def test_dynamic_turnover_consumes_exits_and_partial_history(history):
    panel = history.iloc[:10, :2].copy()
    panel.iloc[7:, 0] = np.nan
    p = po.Pipeline(
        "capped",
        po.MinimumVariance(),
        covariance=po.SuppliedCovariance(
            pd.DataFrame(np.eye(2), index=panel.columns, columns=panel.columns)
        ),
        constraints=po.Constraints(max_turnover=0.08),
    )
    study = _study(panel, p, po.Pipeline("ok", po.EqualWeight()))
    with pytest.warns(UserWarning):
        study.validate()
    with pytest.warns(RuntimeWarning):
        run = study.run(save=False)
    result = run.strategies["capped"]
    assert result.status == "failed"
    assert result.failure["date"] == str(panel.index[6].date())
    assert len(result.daily) == 2
    assert result.turnover.iloc[0].planned == pytest.approx(0.5)
    assert result.turnover.iloc[1].planned <= 0.08 + 1e-7
    assert "capped" not in run.performance.index


def test_approximation_and_explicit_max_error(history):
    panel = history.iloc[:12, :2]
    p = po.Pipeline(
        "approx",
        po.RiskParity(po.EqualBudget()),
        covariance=po.SampleCovariance(),
        constraints=po.Constraints(class_bounds={"Equity": {"upper": 0.1}}),
    )
    strict = replace(p, name="strict", max_budget_error=0.01)
    study = _study(panel, p, strict, asset_classes={"Growth": "Equity", "Value": "Bonds"})
    with pytest.warns(RuntimeWarning, match="maximum budget error"):
        run = study.run(save=False)
    assert run.strategies["approx"].status == "success"
    assert run.strategies["approx"].diagnostics.status.eq("approximate").any()
    assert run.strategies["strict"].status == "failed"
    assert not run.strategies["strict"].risk_contributions.empty


def test_all_cash_needs_no_sample_and_benchmark_still_needs_assets(history):
    data = history.iloc[:3]
    pure = po.Pipeline(
        "cash",
        po.MinimumVariance(),
        cash=po.FixedCash(1, 0.05),
        constraints=po.Constraints(class_bounds={"Cash": {"lower": 1}}),
    )
    with pytest.warns(UserWarning, match="benchmark"):
        run = _study(data, pure).run(save=False)
    assert run.benchmark.status == "skipped"
    assert run.strategies["cash"].status == "success"
    assert run.strategies["cash"].holdings.empty
    assert run.strategies["cash"].daily.net_wealth.iloc[-1] == pytest.approx(1.05 ** (1 / 252))
    assert run.performance.empty


def test_dimension_failure_before_decomposition_and_independent_survivor(history, monkeypatch):
    panel = history.iloc[:10]
    p = po.Pipeline("pca", po.MinimumVariance(), forecast=po.WeightedPCA(n_components=5, theta=1.0))
    other = po.Pipeline("live", po.EqualWeight())
    study = _study(panel, p, other)
    monkeypatch.setattr(
        np.linalg, "svd", lambda *a, **k: pytest.fail("decomposition during preparation")
    )
    with pytest.warns(UserWarning, match="components"):
        prepared = study.validate()
    assert list(prepared.skipped) == ["pca"]
    assert study.run(save=False).strategies["live"].status == "success"


def test_static_forecast_preparation_reuses_aligned_matrices(history, monkeypatch):
    from portfolio_opt import pipeline

    x = history.iloc[:11, :2]
    covariance = x.cov() * 252
    p = replace(_variance(), covariance=po.SuppliedCovariance(covariance))
    checks = []
    original = pipeline.covariance_array

    def check(*args, **kwargs):
        checks.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "covariance_array", check)
    study = _study(x, p)
    prepared = study.validate()
    assert len(prepared.pipelines["fit"].decisions) == 6
    assert len(checks) == 1
    assert study.run(save=False).strategies["fit"].status == "success"
    assert len(checks) == 1
    covariance.iloc[0, 0] *= 2
    assert study.validate() is not prepared
    assert len(checks) == 2


def test_supplied_forecast_still_respects_rolling_warmup(history):
    x = history.iloc[:4]
    p = po.Pipeline(
        "short", po.MaximumReturn(), mean=po.SuppliedMean(dict.fromkeys(x.columns, 0.1))
    )
    with pytest.warns(UserWarning, match="no scheduled execution") as log:
        ready = _study(x, p).validate()
    assert len(log) == 1
    assert set(ready.skipped) == {"short", "benchmark/equal_weight"}


def test_fixed_sample_new_listing_depends_on_usable_forecast(history):
    x = history.iloc[:14, :2].copy()
    x.iloc[:10, 1] = np.nan
    p = po.Pipeline(
        "later", po.MaximumReturn(), mean=po.SuppliedMean({"Growth": 0.02, "Value": 0.15})
    )
    study = po.Experiment(
        "listing",
        [p, _variance()],
        returns=x,
        rebalance="daily",
        training=po.Fixed(str(x.index[0].date()), str(x.index[7].date())),
    )
    with pytest.warns(UserWarning, match="missing market"):
        result = study.run(save=False)
    # A quote at execution alone is insufficient. The name must be known by the cutoff.
    weights = result.strategies["later"].targets
    np.testing.assert_allclose(weights.Value, [0, 0, 1, 1, 1], atol=1e-7)
    assert result.strategies["fit"].targets.columns.tolist() == ["Growth"]
    assert result.benchmark.targets.columns.tolist() == ["Growth"]


def test_failure_status_and_warning_are_persisted(history, tmp_path):
    p = po.Pipeline(
        "impossible",
        po.MaximumReturn(target_return=1),
        mean=po.SuppliedMean(dict.fromkeys(history.columns, 0.1)),
    )
    study = _study(
        history.iloc[:9], p, po.Pipeline("assets", po.EqualWeight()), output_dir=tmp_path
    )
    with pytest.warns(RuntimeWarning, match="infeasible") as log:
        result = po.load_experiment(study.run().path)
    strategy = result.strategies["impossible"]
    assert strategy.status == "failed" and result.benchmark.status == "success"
    failure = result.manifest["runtime_failures"][0]
    assert failure["warning"] == str(log[0].message)
    assert failure["solver_status"] == strategy.diagnostics.solver_status.iloc[-1] == "infeasible"
    assert failure["check"] == "optimal solution"
    assert failure["strategy"] == "impossible" and failure["component"] == "maximum_return"
