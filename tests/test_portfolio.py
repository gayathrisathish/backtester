"""Tests for Portfolio: order sizing from target weights, fill booking, daily equity."""

import pytest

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
    (order,) = pf.on_signal(SignalEvent(TOY_DAYS[0], "AAA", 1.0))
    assert order == OrderEvent(TOY_DAYS[0], "AAA", Side.BUY, notional=CAPITAL)


def test_partial_weight_orders_that_share_of_equity():
    _, pf = started()
    (order,) = pf.on_signal(SignalEvent(TOY_DAYS[0], "AAA", 0.25))
    assert order.notional == pytest.approx(0.25 * CAPITAL)


def test_zero_weight_sells_entire_holding_in_shares():
    _, pf = started(2)
    pf.on_fill(buy(1, 100.0, 110.0))
    (order,) = pf.on_signal(SignalEvent(TOY_DAYS[1], "AAA", 0.0))
    assert (order.side, order.quantity, order.notional) == (Side.SELL, 100.0, None)


def test_reducing_weight_sells_shares_valued_at_latest_close():
    _, pf = started(2)
    pf.on_fill(buy(1, 1000.0, 110.0))  # cash 890,000; 1000 shares worth 115,000 at close
    equity = 890_000 + 115_000
    (order,) = pf.on_signal(SignalEvent(TOY_DAYS[1], "AAA", 0.05))
    assert order.side is Side.SELL
    assert order.quantity == pytest.approx((115_000 - 0.05 * equity) / 115.0)


def test_no_order_when_already_at_target_or_nothing_to_sell():
    _, pf = started()
    assert pf.on_signal(SignalEvent(TOY_DAYS[0], "AAA", 0.0)) == []


def test_signal_before_any_price_is_rejected():
    data = toy_handler()
    pf = Portfolio(data, CAPITAL)
    with pytest.raises(ValueError):
        pf.on_signal(SignalEvent(TOY_DAYS[0], "AAA", 1.0))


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
