import numpy as np
import pandas as pd
import pytest

import portfolio_opt as po
from portfolio_opt.market import _calendar, _market


@pytest.mark.parametrize(
    ("kind", "values", "gross", "source", "reason"),
    [
        ("prices", [100.0, None], 100, 0, "delisting"),
        ("prices", [100.0, None, None, 90.0], 90, 3, "suspension"),
        ("prices", [100.0, None, None, 95.0], 95, 3, "suspension"),
        ("returns", [0.05, None, None, -0.10], 90, 3, "suspension"),
        ("returns", [0.05, None], 100, 0, "delisting"),
    ],
)
def test_missing_exit_settles_on_monday_once(kind, values, gross, source, reason):
    dates = pd.bdate_range("2026-01-02", periods=len(values))
    panel = pd.DataFrame({"Stock": values}, index=dates)
    targets = pd.DataFrame({"Stock": 0.0}, index=dates[: min(2, len(values) - 1)])
    run = po.backtest(
        **{kind: panel},
        targets=targets,
        sell_bps=10,
        initial_holdings={"Stock": 1 if kind == "prices" else 100},
    )
    assert run.status == "success"
    assert len(run.orders) == len(run.fills) == 1
    fill = run.fills.iloc[0]
    assert fill.date == dates[1]
    assert fill.source_date == dates[source]
    assert fill.reason == reason
    assert fill.gross == pytest.approx(gross)
    assert fill.fee == pytest.approx(0.001 * gross)
    np.testing.assert_allclose(run.cash.closing_cash, 0.999 * gross)
    np.testing.assert_allclose(run.daily.net_return.iloc[1:], 0)
    assert run.daily.turnover.sum() == pytest.approx(0.5)
    assert run.holdings.empty


def test_both_paths_between_rebalances():
    dates = pd.bdate_range("2026-01-01", periods=5)
    prices = pd.DataFrame({"A": [100.0, 102.0, None, 91.8, 91.8]}, index=dates)
    returns = pd.DataFrame({"A": [0.02, None, -0.10, 0]}, index=dates[1:])
    price = _market(prices, "prices")
    supplied = _market(returns, "returns")
    np.testing.assert_allclose(price.valuation_returns[1:], supplied.valuation_returns)
    np.testing.assert_allclose(supplied.valuation_returns[:, 0], [0.02, 0, -0.10, 0])
    assert supplied.observed[:, 0].tolist() == [True, False, True, True]
    np.testing.assert_allclose(price.returns.A.iloc[1:], returns.A)


def test_old_position_earns_execution_return_and_new_first_earns_next():
    dates = pd.bdate_range("2026-01-02", periods=4)
    panel = pd.DataFrame({"A": [0.0, 0.1, 0.5, 0.0], "B": [0.0, -0.2, 0.15, -0.1]}, index=dates)
    target = pd.DataFrame({"B": [1.0], "A": [0.0]}, index=dates[:1])
    result = po.backtest(panel, target, initial_holdings={"A": 100}, buy_bps=20, sell_bps=10)
    assert result.fills.side.tolist() == ["sell", "buy"]
    np.testing.assert_allclose(result.fills.gross, [110, 110 * 0.999 / 1.002])
    assert result.fills.date.eq(dates[1]).all()
    np.testing.assert_allclose(result.daily.gross_return, [0.1, 0.15, -0.1])
    np.testing.assert_allclose(
        result.daily.net_wealth, 110 * 0.999 / 1.002 * np.cumprod([1, 1.15, 0.9])
    )
    np.testing.assert_allclose(result.holdings.quantity, 110 * 0.999 / 1.002)
    assert result.turnover.planned.iloc[0] == 1.0
    assert result.turnover.actual.iloc[0] == pytest.approx((1 + 0.999 / 1.002) / 2)
    assert result.cash.closing_cash.min() >= 0
    assert result.holdings.asset.eq("B").all()


def test_fee_adjusted_fractional_targets_and_drift():
    dates = pd.bdate_range("2026-01-02", periods=6)
    panel = pd.DataFrame(
        {
            "A": [100.0, 110.0, 121.0, 121.0, 130.0, 130.0],
            "B": [50.0, 50.0, 50.0, 55.0, 55.0, 58.0],
        },
        index=dates,
    )
    targets = pd.DataFrame({"A": [0.3, 0.5], "B": [0.6, 0.4]}, index=dates[[0, 2]])
    result = po.backtest(
        prices=panel, targets=targets, buy_bps=15, sell_bps=8, initial_cash=100.0, annual_rate=0.04
    )
    np.testing.assert_allclose(result.daily.net_wealth.iloc[0], 100 / (1 + 0.0015 * 0.9))
    assert set(result.orders.date) == set(dates[[1, 3]])
    assert result.turnover.planned.iloc[0] == pytest.approx(0.45)
    quantity = result.holdings.pivot(index="date", columns="asset", values="quantity")
    pd.testing.assert_series_equal(quantity.iloc[0], quantity.iloc[1], check_names=False)
    for i, date in enumerate(dates[[1, 3]]):
        held = result.holdings.loc[result.holdings.date == date]
        np.testing.assert_allclose(held.weight, targets.iloc[i])
    cash = result.cash
    np.testing.assert_allclose(
        cash.closing_cash,
        cash.opening_cash + cash.interest + cash.sales - cash.purchases - cash.fees,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        cash.interest.iloc[1:], cash.opening_cash.iloc[1:] * (1.04 ** (1 / 252) - 1)
    )


def test_ruin_booked_and_no_trade_after():
    dates = pd.bdate_range("2025-03-03", periods=5)
    panel = pd.DataFrame({"A": [0.0, 0.1, -1.0, 0.3, 0.1]}, index=dates)
    run = po.backtest(panel, pd.DataFrame({"A": 1.0}, index=dates[[0, 1, 2]]))
    assert run.status == "ruin"
    np.testing.assert_allclose(run.daily.net_return, [0, -1])
    np.testing.assert_allclose(run.daily.turnover, [0.5, 0])
    assert run.daily.net_wealth.iloc[-1] == 0
    assert len(run.fills) == 1


def test_holiday_anchor_lag_and_no_artificial_final_close():
    dates = pd.bdate_range("2025-04-07", "2025-04-30").difference(
        pd.to_datetime(["2025-04-18", "2025-04-21"])
    )
    end = _calendar(dates, "weekly", "period_end", 1)
    start = _calendar(dates, "weekly", "next_period_start", 1)
    assert dates[end].equals(pd.to_datetime(["2025-04-11", "2025-04-17", "2025-04-25"]))
    assert dates[start].equals(pd.to_datetime(["2025-04-14", "2025-04-22", "2025-04-28"]))
    assert dates[start[1] - 1] == pd.Timestamp("2025-04-17")
    assert set(_calendar(dates, "biweekly", "period_end", 1)) <= set(end)


def test_invalid_inputs(history):
    target = pd.DataFrame(0.25, index=history.index[:1], columns=history.columns)
    for kwargs in [
        dict(execution_lag=0),
        dict(execution_lag=-1),
        dict(buy_bps=-1),
        dict(prices=history),
        dict(initial_holdings={"Gold": -1}),
    ]:
        with pytest.raises(ValueError):
            po.backtest(history, target, **kwargs)
    for bad in [
        target * 2,
        target * -1,
        target.rename(columns={"Gold": "X"}),
        target.set_axis(history.index[-1:]),
    ]:
        with pytest.raises(ValueError):
            po.backtest(history, bad)
