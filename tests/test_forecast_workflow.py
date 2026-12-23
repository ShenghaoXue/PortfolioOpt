"""Cross-check the typed workflow against independent standalone inputs and outputs."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po
from portfolio_opt import dispatch


def _single(panel, pipelines, **options):
    return po.Experiment(
        "forecasts",
        pipelines,
        returns=panel,
        rebalance="daily",
        training=po.Rolling(len(panel) - 1),
        **options,
    )


def test_joint_outputs_feed_different_consumers(history):
    x = history.iloc[:60, :3]
    train = x.iloc[:-1]
    weighted = po.WeightedPCA(2, 0.65)
    joint = po.weighted_pca_moments(train, n_components=2, theta=0.65)
    arithmetic = po.estimate(train, method="sample")
    runs = [
        (po.Pipeline("joint", po.QuadraticUtility(), forecast=weighted), joint),
        (
            po.Pipeline(
                "retained", po.QuadraticUtility(), forecast=weighted, mean=po.ArithmeticMean()
            ),
            po.Moments(arithmetic.expected_returns, joint.covariance),
        ),
        (
            po.Pipeline(
                "projected",
                po.QuadraticUtility(),
                forecast=weighted,
                covariance=po.SampleCovariance(),
            ),
            po.Moments(joint.expected_returns, arithmetic.covariance),
        ),
        (
            po.Pipeline(
                "external",
                po.QuadraticUtility(),
                covariance=po.SuppliedCovariance(joint.covariance.iloc[::-1]),
                mean=po.SuppliedMean(joint.expected_returns.iloc[::-1]),
            ),
            joint,
        ),
    ]
    plan = _single(x, [p for p, _ in runs]).to_config()
    result = po.from_config(plan, returns=x).run(save=False)
    assert not result.manifest["warnings"]
    for p, expected in runs:
        actual = result.strategies[p.name].targets.iloc[0][x.columns]
        np.testing.assert_allclose(actual, po.mean_variance(expected, "utility").weights, atol=1e-8)


def test_fixed_estimate_new_views_and_information_cutoff(history, monkeypatch):
    x = history.iloc[:22, :2]
    classes = x.columns
    dates = x.index
    prior = pd.Series(0.0, index=classes)
    views = po.Dated({str(dates[16].date()): {"spread": po.View.relative(*classes, -0.5, 1.0)}})
    component = po.BlackLitterman(prior=prior, views=views, tau=0.1)
    p = po.Pipeline(
        "new_views", po.QuadraticUtility(), covariance=po.SampleCovariance(), forecast=component
    )
    study = po.Experiment(
        "fixed",
        [p],
        returns=x,
        training=po.Fixed(str(dates[0].date()), str(dates[12].date())),
        rebalance="daily",
    )
    plan = study.to_config()
    calls = []
    covariance = dispatch._covariance

    def observe(raw, *args):
        calls.append(raw.copy())
        return covariance(raw, *args)

    monkeypatch.setattr(dispatch, "_covariance", observe)
    run = po.from_config(plan, returns=x).run(save=False)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], x.iloc[:13])
    w = run.strategies["new_views"].targets
    assert w.index[0] == dates[13]
    np.testing.assert_allclose(w.loc[: dates[15], "Growth"], w.Growth.iloc[0], atol=1e-9)
    assert w.loc[dates[16], "Growth"] < w.loc[dates[15], "Growth"] - 0.1
    changed = x.copy()
    changed.iloc[13:] *= 2
    other = po.from_config(plan, returns=changed).run(save=False)
    pd.testing.assert_frame_equal(w, other.strategies["new_views"].targets)


def test_dated_forecasts_are_aligned_at_cutoff(history):
    x = history.iloc[:14, :2]
    dates = x.index
    means = pd.DataFrame([[0.1, 0.0], [0.0, 0.1]], index=dates[[0, 11]], columns=x.columns[::-1])
    p = po.Pipeline("forecast", po.MaximumReturn(), mean=po.SuppliedMean(means))
    study = po.Experiment("fixed", [p], returns=x, training=po.Rolling(10), rebalance="daily")
    plan = study.to_config()
    bound = po.from_config(plan, returns=x)
    assert bound.to_config() == plan
    weights = bound.run(save=False).strategies["forecast"].targets
    np.testing.assert_allclose(weights.Growth, [0.0, 0.0, 1.0, 1.0], atol=1e-8)


def test_dated_scenarios_exclude_future_through_replay(history):
    x = history.iloc[:25, :2]
    values = x.copy()
    values.iloc[-1] = [-1.0, 0.06]
    pipeline = po.Pipeline("cvar", po.MinimumCVaR(0.8), scenarios=po.SuppliedScenarios(values))
    config = _single(x, [pipeline]).to_config()
    replay = po.from_config(config, returns=x)
    sample = replay.validate().pipelines["cvar"].decisions[0].inputs["scenarios"]
    np.testing.assert_allclose(sample, x.iloc[:-1])
    result = replay.run(save=False)
    target = result.strategies["cvar"].targets.iloc[0][x.columns]
    np.testing.assert_allclose(
        target, po.minimum_cvar(x.iloc[:-1], confidence=0.8).weights, atol=1e-9
    )


def test_posterior_routing_seeds_and_draw_diagnostics(history, tmp_path):
    x = history.iloc[:41, :3]
    options = dict(model="niw", draws=60, chains=2, warmup=2, seed=92)
    posterior = po.sample_posterior(x.iloc[:-1], **options)
    np.testing.assert_allclose(
        posterior.conditional_covariance, posterior.covariance_draws.mean((0, 1)) * 252
    )
    np.testing.assert_allclose(
        posterior.mean_covariance, np.cov(posterior.mean_draws.reshape(-1, 3).T, ddof=0) * 252
    )
    np.testing.assert_allclose(
        posterior.conditional_covariance + posterior.mean_covariance,
        posterior.predictive_covariance,
    )
    p = po.Pipeline("predictive", po.MinimumVariance(), forecast=po.Bayesian(**options))
    q = replace(
        p, name="conditional", forecast=replace(p.forecast, covariance_output="conditional")
    )
    r = replace(p, name="draws", allocation=po.MinimumCVaR(0.8), scenarios=po.Predictive())
    study = _single(x, [p, q, r], output_dir=tmp_path)
    run = po.load_experiment(study.run().path)
    expected = [
        po.mean_variance(posterior.predictive),
        po.mean_variance(po.Moments(posterior.posterior_mean, posterior.conditional_covariance)),
        po.minimum_cvar(posterior.predictive_returns, confidence=0.8),
    ]
    for spec, reference in zip([p, q, r], expected, strict=True):
        strategy = run.strategies[spec.name]
        np.testing.assert_allclose(
            strategy.targets.iloc[0][x.columns], reference.weights, atol=1e-8
        )
        diag = strategy.diagnostics
        np.testing.assert_allclose(
            diag.loc[diag.component == "bayesian", "rhat"], posterior.diagnostics.rhat
        )
        assert run.manifest["seeds"][spec.name] == 92


def test_factor_and_asset_identities_never_cluster(history, monkeypatch):
    from portfolio_opt import risk

    monkeypatch.setattr(risk, "linkage", lambda *args, **kw: pytest.fail("clustering outside HRP"))
    x = history.iloc[:80]
    names = x.columns
    b = dict(zip(names, [0.1, 0.2, 0.3, 0.4], strict=True))
    eye = pd.DataFrame(np.eye(4), index=names, columns=names)
    p = po.Pipeline(
        "KRP", po.RiskParity(po.FixedBudget(b), measure="fourth_moment"), scenarios=po.Historical()
    )
    q = po.Pipeline(
        "KFRP", po.KurtosisFactorRiskParity(po.FactorBudget(b), loadings=eye.iloc[::-1])
    )
    result = po.from_config(_single(x, [p, q]).to_config(), returns=x).run(save=False)
    krp, factor = result.strategies.values()
    np.testing.assert_allclose(krp.targets, factor.targets, atol=1e-10)
    np.testing.assert_allclose(
        krp.risk_contributions.realized, factor.risk_contributions.realized, atol=1e-9
    )
    np.testing.assert_allclose(factor.risk_contributions.residual, 0.0, atol=1e-12)


def test_scenario_csv_keeps_cutoffs_and_numeric_labels_through_replay(history, tmp_path):
    x = history.iloc[:12, :2].set_axis(["003", "NA"], axis=1)
    values = x.copy()
    values.iloc[-1] = [-1.0, 0.0]
    values.to_csv(tmp_path / "scenarios.csv")
    cov = pd.DataFrame(np.eye(2), index=x.columns, columns=x.columns)
    cov.to_csv(tmp_path / "forecast.csv")
    plan = {
        "name": "dated",
        "returns": x,
        "rebalance": "daily",
        "training": {"type": "rolling", "observations": 9},
        "pipelines": [
            {
                "name": "tail",
                "allocation": {"type": "minimum_cvar", "confidence": 0.8},
                "scenarios": {"type": "supplied", "values": {"csv": "scenarios.csv"}},
            },
            {
                "name": "minimum",
                "allocation": {"type": "minimum_variance"},
                "covariance": {"type": "supplied", "values": {"csv": "forecast.csv"}},
            },
        ],
    }
    bound = po.from_config(plan, base_dir=tmp_path)
    for study in [bound, po.from_config(bound.to_config(), returns=x)]:
        prepared = study.validate()
        assert not prepared.skipped
        for n, decision in enumerate(prepared.pipelines["tail"].decisions, 9):
            np.testing.assert_allclose(decision.inputs["scenarios"], x.iloc[:n])
        np.testing.assert_allclose(
            prepared.pipelines["minimum"].decisions[0].inputs["covariance"], cov
        )


def test_future_omega_waits_for_views(history):
    x = history.iloc[:15, :2]
    available = str(x.index[11].date())
    f = po.BlackLitterman(
        prior=dict.fromkeys(x.columns, 0),
        views=po.Dated({available: {"view": po.View.absolute(x.columns[0], 0.12)}}),
        omega=po.Dated({available: pd.DataFrame([[0.01]], index=["view"], columns=["view"])}),
    )
    p = po.Pipeline("views", po.MaximumReturn(), forecast=f, covariance=po.SampleCovariance())
    study = po.Experiment("views", [p], returns=x, training=po.Rolling(10), rebalance="daily")
    plan = po.from_config(study.to_config(), returns=x).validate()
    assert not plan.skipped
    d = plan.pipelines["views"].decisions
    assert d[1].inputs["views"]["errors"] is None
    np.testing.assert_allclose(d[2].inputs["views"]["errors"], [[0.01]])


def test_allocator_selection_matches_standalone_numerics_after_replay(history):
    x = history.iloc[:82]
    data = x.iloc[:-1]
    sample = po.estimate(data, method="sample")
    market = dict.fromkeys(x.columns, 1 / len(x.columns))
    equilibrium = po.Moments(po.equilibrium_returns(sample.covariance, market), sample.covariance)
    reference = dict(zip(x.columns, [0.1, 0.2, 0.3, 0.4], strict=True))
    model = po.SampleCovariance()
    factors = data.iloc[:, :2]
    cases = [
        (
            po.Pipeline("hrp", po.HierarchicalRiskParity(), covariance=model),
            po.hierarchical_risk_parity(sample),
        ),
        (
            po.Pipeline("diversify", po.MaximumDiversification(), covariance=model),
            po.maximum_diversification(sample),
        ),
        (
            po.Pipeline("track", po.MinimumTrackingError(target=reference), covariance=model),
            po.minimum_tracking_error(sample, reference),
        ),
        (
            po.Pipeline(
                "tangent", po.MaximumSharpe(), mean=po.Equilibrium(market), covariance=model
            ),
            po.mean_variance(equilibrium, "max_sharpe"),
        ),
        (
            po.Pipeline(
                "frontier",
                po.EfficientFrontier(point=1, points=3),
                mean=po.ArithmeticMean(),
                covariance=model,
            ),
            po.efficient_frontier(sample, points=3)[1],
        ),
        (
            po.Pipeline("utility", po.ScenarioUtility(risk_aversion=4), scenarios=po.Historical()),
            po.scenario_utility(data, risk_aversion=4),
        ),
        (
            po.Pipeline(
                "loadings", po.KurtosisFactorRiskParity(po.EqualBudget(), factor_returns=factors)
            ),
            po.kurtosis_factor_risk_parity(data, factor_returns=factors),
        ),
        (
            po.Pipeline("factors", po.KurtosisFactorRiskParity(po.EqualBudget(), n_components=2)),
            po.kurtosis_factor_risk_parity(data, n_components=2),
        ),
    ]
    plan = _single(x, [p for p, _ in cases]).to_config()
    run = po.from_config(plan, returns=x).run(save=False)
    assert not run.manifest["warnings"]
    for pipeline, expected in cases:
        result = run.strategies[pipeline.name]
        assert result.status == "success"
        np.testing.assert_allclose(result.targets.iloc[0][x.columns], expected.weights, atol=1e-7)


def test_robust_posterior_uncertainty_uses_annual_mean_units(history):
    x = history.iloc[:51, :3]
    data = x.iloc[:-1]
    annual = 12
    model = po.QuadraticUtility(risk_aversion=4, mean_uncertainty="posterior")
    settings = dict(model="niw", draws=50, warmup=0, chains=2, seed=321)
    bayes = po.sample_posterior(data, periods_per_year=annual, **settings)
    market = dict.fromkeys(data.columns, 1 / 3)
    base = po.estimate(data, periods_per_year=annual, method="sample")
    bl = po.black_litterman(base, market)
    cases = [
        (
            po.Pipeline("bayes", model, forecast=po.Bayesian(**settings)),
            bayes.predictive,
            bayes.mean_covariance * annual,
        ),
        (
            po.Pipeline(
                "views",
                model,
                forecast=po.BlackLitterman(market_weights=market),
                covariance=po.SampleCovariance(),
            ),
            bl.posterior,
            bl.mean_covariance,
        ),
    ]
    run = _single(x, [p for p, _, _ in cases], periods_per_year=annual).run(save=False)
    for p, moments, uncertainty in cases:
        expected = po.mean_variance(
            moments, "utility", risk_aversion=4, mean_uncertainty=uncertainty
        )
        np.testing.assert_allclose(
            run.strategies[p.name].targets.iloc[0][data.columns], expected.weights, atol=1e-7
        )
