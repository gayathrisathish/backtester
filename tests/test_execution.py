"""Tests for SimulatedExecutionHandler: next-bar-open fills, no costs."""

import pytest

from backtester.events import OrderEvent, Side
from backtester.execution import SimulatedExecutionHandler
from tests.conftest import TOY_DAYS, toy_bars, toy_handler

# Toy prices: day i has open 100 + 10i and close 105 + 10i.


def test_order_never_fills_on_the_bar_it_was_decided_on():
    data = toy_handler()
    broker = SimulatedExecutionHandler(data)
    today = data.update_bars()
    broker.on_order(OrderEvent(today.date, "AAA", Side.BUY, notional=1100.0))
    # Even if the broker is asked again on the same day, nothing fills.
    assert broker.on_market(today) == []
    assert len(broker.pending_orders) == 1


def test_notional_order_fills_at_next_open():
    data = toy_handler()
    broker = SimulatedExecutionHandler(data)
    day0 = data.update_bars()
    broker.on_order(OrderEvent(day0.date, "AAA", Side.BUY, notional=1100.0))
    fills = broker.on_market(data.update_bars())
    assert len(fills) == 1
    fill = fills[0]
    assert fill.date == TOY_DAYS[1]
    assert fill.fill_price == 110.0  # day 1 open, not day 0 close (105) or day 1 close (115)
    assert fill.quantity == pytest.approx(10.0)  # 1100 / 110
    assert fill.commission == 0.0
    assert broker.pending_orders == []


def test_quantity_order_fills_exact_quantity():
    data = toy_handler()
    broker = SimulatedExecutionHandler(data)
    day0 = data.update_bars()
    broker.on_order(OrderEvent(day0.date, "AAA", Side.SELL, quantity=3.5))
    (fill,) = broker.on_market(data.update_bars())
    assert (fill.side, fill.quantity, fill.fill_price) == (Side.SELL, 3.5, 110.0)


def test_order_waits_through_a_gap_in_the_stock():
    gappy = [b for b in toy_bars() if b.date != TOY_DAYS[1]]
    data = toy_handler(gappy)
    broker = SimulatedExecutionHandler(data)
    day0 = data.update_bars()
    broker.on_order(OrderEvent(day0.date, "AAA", Side.BUY, notional=1200.0))
    assert broker.on_market(data.update_bars()) == []  # no AAA bar on day 1
    (fill,) = broker.on_market(data.update_bars())
    assert fill.date == TOY_DAYS[2]
    assert fill.fill_price == 120.0


def test_order_after_last_bar_stays_unfilled():
    data = toy_handler()
    broker = SimulatedExecutionHandler(data)
    last = None
    while (event := data.update_bars()) is not None:
        last = event
    broker.on_order(OrderEvent(last.date, "AAA", Side.BUY, notional=100.0))
    assert broker.on_market(last) == []
    assert len(broker.pending_orders) == 1
