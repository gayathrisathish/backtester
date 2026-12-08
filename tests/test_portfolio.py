"""Tests for Portfolio: order sizing from target weights, fill booking, daily equity."""

import pytest

from backtester.data import Bar, HistoricDataHandler
from backtester.events import FillEvent, OrderEvent, Side, SignalEvent
from backtester.portfolio import Portfolio
from tests.conftest import TOY_DAYS, toy_handler

# Toy prices: day i has open 100 + 10i and close 105 + 10i.
CAPITAL = 1_000_000.0


def started(days: int = 1):
    """A fresh portfolio whose data handler has been advanced ``days`` trading days."""
    data = toy_handler()
    for _ in range(days):
        data.update_bars()
    return data, Portfolio(data, CAPITAL)


def buy(day_index: int, quantity: float, price: float) -> FillEvent:
    return FillEvent(TOY_DAYS[day_index], "AAA", Side.BUY, quantity, price)


def test_starts_all_cash():
    _, pf = started()
    assert pf.cash == CAPITAL
    assert pf.positions == {}
    assert pf.total_equity() == CAPITAL


def test_full_weight_from_cash_orders_all_cash_in_rupees():
    _, pf = started()
    (order,) = pf.on_signal(SignalEvent(TOY_DAYS[0], {"AAA": 1.0}))
    assert order == OrderEvent(TOY_DAYS[0], "AAA", Side.BUY, notional=CAPITAL)


def test_partial_weight_orders_that_share_of_equity():
    _, pf = started()
    (order,) = pf.on_signal(SignalEvent(TOY_DAYS[0], {"AAA": 0.25}))
    assert order.notional == pytest.approx(0.25 * CAPITAL)


def test_zero_weight_sells_entire_holding_in_shares():
    _, pf = started(2)
    pf.on_fill(buy(1, 100.0, 110.0))
    (order,) = pf.on_signal(SignalEvent(TOY_DAYS[1], {"AAA": 0.0}))
    assert (order.side, order.quantity, order.notional) == (Side.SELL, 100.0, None)


def test_reducing_weight_sells_shares_valued_at_latest_close():
    _, pf = started(2)
    pf.on_fill(buy(1, 1000.0, 110.0))  # cash 890,000; 1000 shares worth 115,000 at close
    equity = 890_000 + 115_000
    (order,) = pf.on_signal(SignalEvent(TOY_DAYS[1], {"AAA": 0.05}))
    assert order.side is Side.SELL
    assert order.quantity == pytest.approx((115_000 - 0.05 * equity) / 115.0)


def test_no_order_when_already_at_target_or_nothing_to_sell():
    _, pf = started()
    assert pf.on_signal(SignalEvent(TOY_DAYS[0], {"AAA": 0.0})) == []


def test_signal_before_any_price_is_rejected():
    data = toy_handler()
    pf = Portfolio(data, CAPITAL)
    with pytest.raises(ValueError):
        pf.on_signal(SignalEvent(TOY_DAYS[0], {"AAA": 1.0}))


def test_fills_move_cash_and_shares():
    _, pf = started(2)
    pf.on_fill(buy(1, 100.0, 110.0))
    assert pf.cash == pytest.approx(CAPITAL - 11_000)
    assert pf.positions == {"AAA": 100.0}
    pf.on_fill(FillEvent(TOY_DAYS[1], "AAA", Side.SELL, 100.0, 110.0))
    assert pf.cash == pytest.approx(CAPITAL)
    assert pf.positions == {}  # a closed position is removed, not left at 0
    assert len(pf.fills) == 2


def test_overselling_and_overdraft_are_refused():
    _, pf = started(2)
    with pytest.raises(RuntimeError, match="exceeds holding"):
        pf.on_fill(FillEvent(TOY_DAYS[1], "AAA", Side.SELL, 1.0, 110.0))
    with pytest.raises(RuntimeError, match="negative"):
        pf.on_fill(buy(1, CAPITAL, 110.0))


def test_huge_full_cash_buy_tolerates_float_noise_but_not_overdraft():
    # quantity = notional / price, booked as quantity * price, overshoots this notional by
    # ~7.6e-6 rupees: above the fixed 1e-6 floor, but only ~1.5e-16 of the trade value.
    capital, price = 50_123_456_789.37, 337.27
    data = toy_handler()
    data.update_bars()
    pf = Portfolio(data, capital)
    fill = FillEvent(TOY_DAYS[0], "AAA", Side.BUY, capital / price, price)
    assert capital - fill.gross_value < -1e-6  # guards that this case really overshoots
    pf.on_fill(fill)
    assert pf.cash == 0.0  # residual is clamped to zero, not left as tiny debt
    assert pf.positions == {"AAA": capital / price}

    # A real overdraft at the same scale (one extra rupee) is still refused.
    pf = Portfolio(data, capital)
    with pytest.raises(RuntimeError, match="negative"):
        pf.on_fill(FillEvent(TOY_DAYS[0], "AAA", Side.BUY, (capital + 1.0) / price, price))


def test_mark_to_market_uses_latest_close():
    data, pf = started(2)
    pf.on_fill(buy(1, 100.0, 110.0))
    point = pf.mark_to_market(data.current_date)
    assert point.holdings_value == pytest.approx(100 * 115.0)
    assert point.total == pytest.approx(CAPITAL - 11_000 + 11_500)
    frame = pf.equity_frame()
    assert list(frame.columns) == ["cash", "holdings_value", "total"]
    assert frame["total"].iloc[-1] == pytest.approx(point.total)


def test_initial_capital_must_be_positive():
    with pytest.raises(ValueError):
        Portfolio(toy_handler(), 0)


# ----- Phase 5: target portfolios over many stocks ----------------------------------------


def three_stocks(days: int = 1, gone_after: int | None = None):
    """AAA closes at 100, BBB at 50, CCC at 200 on every day. CCC optionally stops early."""
    ccc_days = TOY_DAYS if gone_after is None else TOY_DAYS[: gone_after + 1]
    bars = [
        *[Bar(d, "AAA", 100.0, 100.0, 100.0, 100.0, 1.0) for d in TOY_DAYS],
        *[Bar(d, "BBB", 50.0, 50.0, 50.0, 50.0, 1.0) for d in TOY_DAYS],
        *[Bar(d, "CCC", 200.0, 200.0, 200.0, 200.0, 1.0) for d in ccc_days],
    ]
    data = HistoricDataHandler(bars, TOY_DAYS, ["AAA", "BBB", "CCC"], TOY_DAYS[0], TOY_DAYS[-1])
    for _ in range(days):
        data.update_bars()
    return data, Portfolio(data, CAPITAL)


def holding(pf: Portfolio, day: int, symbol: str, quantity: float, price: float) -> None:
    pf.on_fill(FillEvent(TOY_DAYS[day], symbol, Side.BUY, quantity, price))


def test_target_portfolio_from_cash_buys_each_weight():
    _, pf = three_stocks()
    orders = pf.on_signal(SignalEvent(TOY_DAYS[0], {"AAA": 0.5, "BBB": 0.3, "CCC": 0.2}))
    assert [(o.symbol, o.side) for o in orders] == [
        ("AAA", Side.BUY),
        ("BBB", Side.BUY),
        ("CCC", Side.BUY),
    ]
    assert [o.notional for o in orders] == pytest.approx([500_000, 300_000, 200_000])


def test_rebalance_sells_first_and_drops_what_is_not_listed():
    _, pf = three_stocks(2)
    holding(pf, 0, "AAA", 5000, 100.0)  # 500,000 in AAA
    holding(pf, 0, "CCC", 1000, 200.0)  # 200,000 in CCC; 300,000 cash
    orders = pf.on_signal(SignalEvent(TOY_DAYS[1], {"AAA": 0.3, "BBB": 0.6}))
    assert [(o.symbol, o.side) for o in orders] == [
        ("AAA", Side.SELL),
        ("CCC", Side.SELL),
        ("BBB", Side.BUY),
    ]
    sell_aaa, sell_ccc, buy_bbb = orders
    assert sell_aaa.quantity == pytest.approx(2000)  # 500k -> 300k at 100
    assert sell_ccc.quantity == 1000  # not in the target: sold completely
    assert buy_bbb.notional == pytest.approx(600_000)  # paid for by cash + sells


def test_buys_are_scaled_to_cash_plus_expected_sells():
    _, pf = three_stocks(2)
    holding(pf, 0, "AAA", 10_000, 100.0)  # fully invested, no cash
    pf.on_fill(FillEvent(TOY_DAYS[1], "AAA", Side.SELL, 1, 100.0, commission=40.0))
    # cash 60; equity 999,960. Target: 50% AAA, 50% BBB. Sell ~5000 AAA, buy ~500k BBB.
    orders = pf.on_signal(SignalEvent(TOY_DAYS[1], {"AAA": 0.5, "BBB": 0.5}))
    sell, buy = orders
    assert buy.notional <= pf.cash + sell.quantity * 100.0 + 1e-6


def test_ended_stock_is_skipped_by_rebalance_and_exited_once():
    data, pf = three_stocks(2, gone_after=0)  # CCC's last bar is day 0; ended on day 1
    holding(pf, 0, "CCC", 1000, 200.0)
    orders = pf.on_signal(SignalEvent(TOY_DAYS[1], {"AAA": 0.5, "CCC": 0.5}))
    assert [o.symbol for o in orders] == ["AAA"]  # no buy, no sell for CCC here
    (exit_order,) = pf.exit_ended_positions(TOY_DAYS[1])
    assert (exit_order.symbol, exit_order.side, exit_order.quantity) == ("CCC", Side.SELL, 1000)
    assert pf.exit_ended_positions(TOY_DAYS[1]) == []  # not ordered twice
    assert pf.total_equity() == pytest.approx(CAPITAL)  # valued at its last close meanwhile


def test_signal_for_unknown_symbol_is_an_error():
    _, pf = three_stocks()
    with pytest.raises(KeyError):
        pf.on_signal(SignalEvent(TOY_DAYS[0], {"TYPO": 1.0}))


def test_turnover_and_costs_are_recorded_per_rebalance():
    _, pf = three_stocks(3)
    pf.on_signal(SignalEvent(TOY_DAYS[0], {"AAA": 1.0}))
    pf.on_fill(FillEvent(TOY_DAYS[1], "AAA", Side.BUY, 9_990, 100.0, commission=10, slippage=2))
    pf.on_signal(SignalEvent(TOY_DAYS[1], {"AAA": 0.5, "BBB": 0.5}))
    pf.on_fill(FillEvent(TOY_DAYS[2], "AAA", Side.SELL, 5_000, 100.0, commission=5, slippage=1))
    pf.on_fill(FillEvent(TOY_DAYS[2], "BBB", Side.BUY, 9_000, 50.0, commission=4, slippage=1))
    first, second = pf.rebalances
    assert (first.bought, first.sold, first.fills) == (999_000, 0, 1)
    assert first.turnover == pytest.approx(0.4995)  # investing from cash counts half
    assert second.equity == pytest.approx(CAPITAL - 10)
    assert second.turnover == pytest.approx((500_000 + 450_000) / 2 / (CAPITAL - 10))
    assert second.costs == pytest.approx(11)
    frame = pf.rebalance_frame()
    assert frame["commission"].sum() == pytest.approx(pf.total_commission)
    assert frame["slippage"].sum() == pytest.approx(pf.total_slippage)
