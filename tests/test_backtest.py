import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po


def test_next_close_drift_turnover_and_net_accounting():
    dates = pd.date_range("2020-01-01", periods=6)
    returns = pd.DataFrame(
        {"A": [0, 0.90, 0.20, 0, 0, 0], "B": [0, -0.90, 0, 0.10, -0.1, 0.20]}, index=dates
    )
    targets = pd.DataFrame({"B": [0.5, 1.0], "A": [0.5, 0]}, index=dates[[0, 2]])
    result = po.backtest(returns, targets, execution_lag=1, transaction_cost_bps=10)
    assert result.trades.index.equals(dates[[1, 3]])
    assert result.daily.index.equals(dates[2:])
    np.testing.assert_allclose(result.held_weights.iloc[0], [0.5, 0.5])
    np.testing.assert_allclose(result.held_weights.iloc[1], [6 / 11, 5 / 11])
    np.testing.assert_allclose(result.held_weights.iloc[2:], [[0, 1], [0, 1]])
    # After two periods, the sleeves are worth .60 and .55 before rebalancing.
    drifted = 0.60 / 1.15
    np.testing.assert_allclose(result.trades.iloc[1], [-drifted, drifted])
    np.testing.assert_allclose(result.daily.turnover, [1, 0, 2 * drifted, 0])
    np.testing.assert_allclose(result.daily.gross_return, [0.1, 0.10 * 5 / 11, -0.1, 0.2])
    nav = (1 - 0.001) * 1.15 * (1 - 0.001 * 2 * drifted) * 0.90 * 1.20
    assert result.daily.net_nav.iloc[-1] == pytest.approx(nav)
    metrics = result.metrics(periods_per_year=4)
    assert metrics.total_return == pytest.approx(nav - 1)
    assert metrics.cagr == pytest.approx(nav - 1)
    assert metrics.annual_turnover == pytest.approx(1 + 2 * drifted)
    assert metrics.max_drawdown == pytest.approx((1 - 0.001 * 2 * drifted) * 0.9 - 1)
    assert result.daily.trade_executed.to_list() == [True, False, True, False]


def test_first_loss_counts_as_drawdown_and_zero_lag():
    returns = pd.DataFrame({"A": [0.95, -0.20, 0.05, 0.05]})
    result = po.backtest(
        returns, pd.DataFrame({"A": [1.0]}), execution_lag=0, transaction_cost_bps=0
    )
    assert result.daily.index[0] == 1
    assert result.metrics().max_drawdown == pytest.approx(-0.20)
    np.testing.assert_allclose(result.daily.net_nav, [0.8, 0.84, 0.882])


def test_no_lookahead_and_history_length(history):
    seen = []

    def strategy(sample):
        seen.append(sample.copy())
        answer = po.risk_parity(po.estimate(sample, method="sample")).weights
        sample.iloc[:] = 0
        return answer

    original = history.copy()
    first = po.walk_forward(history, strategy, lookback=40, rebalance=10, execution_lag=2)
    pd.testing.assert_frame_equal(history, original)
    for k, window in enumerate(seen):
        pd.testing.assert_frame_equal(window, history.iloc[k * 10 : k * 10 + 40])
    modified = history.copy()
    # Changing all volatilities by the same factor leaves RP weights invariant.
    modified.iloc[140:, 0] *= 4
    second = po.walk_forward(modified, strategy, lookback=40, rebalance=10, execution_lag=2)
    cutoff = history.index[139]
    pd.testing.assert_frame_equal(first.targets.loc[:cutoff], second.targets.loc[:cutoff])
    pd.testing.assert_frame_equal(first.daily.loc[:cutoff], second.daily.loc[:cutoff])
    assert not first.targets.iloc[-3:].equals(second.targets.iloc[-3:])


def test_calendar_rebalance_and_trade_lag(history):
    run = po.walk_forward(
        history,
        lambda sample: po.equal_weight(po.estimate(sample)),
        lookback=25,
        rebalance="quarterly",
    )
    assert run.targets.index.month.tolist() == [3, 6, 9]
    assert run.targets.index.isin(history.index).all()
    assert (
        history.index.get_indexer(run.trades.index)
        == history.index.get_indexer(run.targets.index) + 1
    ).all()
    np.testing.assert_allclose(run.held_weights.sum(axis=1), 1.0)
    assert run.daily.index[0] == history.index[history.index.get_loc(run.trades.index[0]) + 1]


def test_invalid_targets_calendar_and_wealth(history):
    two = pd.DataFrame({"A": [0.01, -0.02, 0.03, 0.04], "B": [0, -1.0, 0, 0]})
    valid = pd.DataFrame({"A": [0.5], "B": [0.5]})
    for signals in [
        valid.rename(columns={"B": "X"}),
        valid * 2,
        valid.set_axis([3]),
        valid.set_axis([5]),
    ]:
        with pytest.raises(ValueError):
            po.backtest(two, signals)
    with pytest.raises(ValueError):
        po.backtest(two, valid, transaction_cost_bps=-1)
    with pytest.raises(ValueError, match="wealth"):
        po.backtest(two, pd.DataFrame({"A": [0.0], "B": [1.0]}), execution_lag=0)
    with pytest.raises(ValueError):
        po.backtest(two * 2, valid)
    with pytest.raises(ValueError):
        po.walk_forward(two, lambda _: valid.iloc[0], lookback=2)
    with pytest.raises(ValueError):
        po.walk_forward(history, lambda _: valid.iloc[0], lookback=30, rebalance="unknown")
    with pytest.raises(ValueError, match="no eligible"):
        po.walk_forward(history, lambda _: valid.iloc[0], lookback=len(history))
    with pytest.raises(ValueError, match="labels") as exc:
        po.walk_forward(history, lambda _: valid.iloc[0], lookback=30)
    assert "Decision date" in exc.value.__notes__[0]


def test_cppi_yearly_reset_and_two_observation_rule():
    dates = pd.to_datetime(["2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03"])
    risky = pd.Series([0, 0.10, -0.20, 0.05], index=dates)
    safe = pd.Series(0.0, index=dates)
    result = po.cppi_sleeve(risky, safe, protection=0.9, multiplier=2, rebalance=1)
    np.testing.assert_allclose(result.risky_weight, [0.2, 0.2, 0.2, 0.2])
    assert result.floor.iloc[2] == pytest.approx(0.9 * 1.02)
    assert result.target_weight.iloc[2] == pytest.approx(2 * (1 - 0.9 / 0.96))
    assert result.nav.iloc[-1] == pytest.approx(1.02 * 0.96 * 1.01)
    assert pd.isna(result.target_weight.iloc[-1])
    with pytest.raises(ValueError):
        po.cppi_sleeve(risky, safe.iloc[:-1])
    with pytest.raises(ValueError):
        po.cppi_sleeve(risky, safe, cap=1.2)


def test_cppi_no_same_day_trading():
    r = pd.Series([-0.2, 0.0, 0.5, 0.5], index=pd.bdate_range("2024-01-02", periods=4))
    result = po.cppi_sleeve(r, r * 0, protection=0.9, multiplier=5, rebalance=1)
    np.testing.assert_allclose(result.risky_weight, [0.5, 0.5, 0, 0], atol=1e-12)
    np.testing.assert_allclose(result.nav, 0.9, atol=1e-12)
