"""Regression checks on targets, settlement, fees and both market adapters."""

import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po


def _market_paths(reopening=90.0):
    dates = pd.bdate_range("2025-12-30", periods=11)
    levels = pd.DataFrame(
        {
            "A": [98, 99, 98, 100, None, None, reopening, 92, 91, 97, 93],
            "B": [40, 43, 41, 41, 42, 43, 42, 40, 41, 40, 38],
            "C": [52, 52, 55, 54, 53, 55, 59, 62, 63, 59, 60],
        },
        index=dates,
    )
    # An independent construction, with the full move on the reopening date.
    r = levels / levels.shift() - 1
    r.loc[dates[6], "A"] = reopening / 100 - 1
    return levels, r.iloc[1:]


def _study(**market):
    pipeline = po.Pipeline(
        "budget",
        po.RiskParity(po.EqualBudget()),
        covariance=po.Diagonal(),
        cash=po.FixedCash(0.15, 0.035),
    )
    study = po.Experiment(
        "audit",
        [pipeline],
        **market,
        rebalance="daily",
        training=po.Rolling(3),
        initial_holdings={"A": 1 if "prices" in market else 100},
        buy_bps=7,
        sell_bps=10,
    )
    with pytest.warns(UserWarning, match="missing market observations") as log:
        prepared = study.validate()
    assert len(log) == 1
    return prepared, study.run(save=False)


def test_market_adapters_match_across_suspension_and_reentry():
    levels, returns = _market_paths()
    _, run = _study(prices=levels)
    _, other = _study(returns=returns)
    for price, supplied in [
        (run.strategies["budget"], other.strategies["budget"]),
        (run.benchmark, other.benchmark),
    ]:
        assert price.status == supplied.status == "success"
        for table in ("target_weights", "turnover", "cash", "returns"):
            pd.testing.assert_frame_equal(price.tables[table], supplied.tables[table])
        for table, columns in [
            ("holdings", ["date", "asset", "value", "weight"]),
            (
                "fills",
                ["date", "source_date", "asset", "side", "reason", "gross", "fee", "cash_flow"],
            ),
        ]:
            pd.testing.assert_frame_equal(
                price.tables[table][columns], supplied.tables[table][columns]
            )
        monday = price.fills[price.fills.date == levels.index[4]]
        assert monday.asset.to_list() == ["A", "B", "C"]
        np.testing.assert_allclose(
            monday.iloc[0][["gross", "fee", "cash_flow"]].to_numpy(dtype=float), [90, 0.09, 89.91]
        )
        assert monday.iloc[0].source_date == levels.index[6]
        assert price.cash.closing_cash.ge(0).all()
    pd.testing.assert_frame_equal(run.performance, other.performance)


def test_future_exit_value_only_changes_settlement_until_seen():
    low, _ = _market_paths(90)
    high, _ = _market_paths(95)
    prepared, run = _study(prices=low)
    changed, other = _study(prices=high)
    dates = low.index
    for name in prepared.pipelines:
        before = prepared.pipelines[name]
        after = changed.pipelines[name]
        for left, right in zip(before.decisions, after.decisions, strict=True):
            assert left.assets.equals(right.assets)
            w = left.window
            if w.cutoff < 6:
                pd.testing.assert_frame_equal(
                    prepared.market.returns.iloc[w.start : w.stop, w.indices],
                    changed.market.returns.iloc[w.start : w.stop, w.indices],
                )
    for first, second in [
        (run.strategies["budget"], other.strategies["budget"]),
        (run.benchmark, other.benchmark),
    ]:
        pd.testing.assert_frame_equal(first.targets.loc[: dates[5]], second.targets.loc[: dates[5]])
        assert first.fills.gross.iloc[0] == pytest.approx(90)
        assert second.fills.gross.iloc[0] == pytest.approx(95)
        for result in (first, second):
            sales = result.fills.loc[result.fills.asset.eq("A") & result.fills.date.le(dates[6])]
            assert sales.date.tolist() == [dates[4]]
            assert not result.holdings[result.holdings.date <= dates[6]].asset.eq("A").any()
    assert run.strategies["budget"].targets.loc[dates[8], "A"] != pytest.approx(
        other.strategies["budget"].targets.loc[dates[8], "A"]
    )


def test_reload_standalone_tail_rule_and_portfolio_cvar(tmp_path):
    panel = pd.DataFrame(
        [[-0.20, 0], [0.10, -0.10]] + [[0.01, 0.01]] * 19,
        index=pd.bdate_range("2025-02-03", periods=21),
        columns=["A", "B"],
    )
    study = po.Experiment(
        "tail",
        [
            po.notebook_pipeline("CVaR"),
            po.Pipeline("portfolio", po.MinimumCVaR(0.95), scenarios=po.Historical()),
        ],
        returns=panel,
        training=po.Rolling(20),
        rebalance="daily",
        output_dir=tmp_path,
    )
    saved = po.load_experiment(study.run().path)
    for result in (saved, saved.replay("repeat", returns=panel).run(save=False)):
        inverse, minimum = result.strategies.values()
        assert inverse.config["allocation"]["method"] == "CVaR"
        assert minimum.config["allocation"]["type"] == "minimum_cvar"
        np.testing.assert_allclose(inverse.targets.iloc[0], [1 / 3, 2 / 3])
        np.testing.assert_allclose(minimum.targets.iloc[0], [0.25, 0.75], atol=1e-7)
        assert (panel.iloc[:20] @ minimum.targets.iloc[0]).min() == pytest.approx(-0.05)


@pytest.mark.parametrize("last,gross,source", [(-0.10, 90, 2), (np.nan, 100, 0)])
def test_initial_return_value_needs_no_prior_observation(last, gross, source):
    dates = pd.bdate_range("2026-01-02", periods=3)
    returns = pd.DataFrame({"A": [np.nan, np.nan, last]}, index=dates)
    result = po.backtest(
        returns,
        pd.DataFrame({"A": [0.0]}, index=dates[:1]),
        initial_holdings={"A": 100},
        sell_bps=10,
    )
    assert result.fills.source_date.iloc[0] == dates[source]
    assert result.fills.reason.iloc[0] == ("suspension" if source else "delisting")
    np.testing.assert_allclose(result.daily.net_wealth, gross * 0.999)


def test_zero_cash_remains_zero_on_complete_loss(tmp_path):
    # Six instances of 1/6 sum to slightly less than one in binary64.
    panel = pd.DataFrame(0.0, index=pd.bdate_range("2026-01-02", periods=6), columns=list("ABCDEF"))
    panel.iloc[3] = -1.0
    study = po.Experiment(
        "loss",
        [
            po.Pipeline("invested", po.EqualWeight()),
            po.Pipeline("cash", po.EqualWeight(), cash=po.FixedCash(1)),
        ],
        rebalance="daily",
        training=po.Rolling(2),
        returns=panel,
        output_dir=tmp_path,
    )
    saved = po.load_experiment(study.run().path)
    assert saved.benchmark.status == saved.strategies["invested"].status == "ruin"
    np.testing.assert_allclose(saved.benchmark.daily.net_return, [0, -1])
    assert saved.benchmark.cash.closing_cash.eq(0).all()
    assert saved.strategies["cash"].daily.net_wealth.eq(1).all()
    assert saved.performance.empty
    assert len(saved.manifest["runtime_failures"]) == 2


def test_cash_only_records_decisions_for_unavailable_assets():
    panel = pd.DataFrame(np.nan, index=pd.bdate_range("2026-01-02", periods=4), columns=["A"])
    study = po.Experiment(
        "cash_only",
        [po.Pipeline("all_cash", po.EqualWeight(), cash=po.FixedCash(1))],
        rebalance="daily",
        training=po.Rolling(2),
        returns=panel,
    )
    with pytest.warns(UserWarning):
        result = study.run(save=False)
    cash = result.strategies["all_cash"]
    assert cash.status == "success"
    assert result.benchmark.status == "skipped"
    assert len(cash.target_weights) == 2
    assert cash.target_weights.cash_weight.eq(1).all()
    assert not cash.target_weights.eligible.any()
    assert cash.fills.empty
