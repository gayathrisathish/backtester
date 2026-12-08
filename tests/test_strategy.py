"""Tests for the buy-and-hold strategy."""

from backtester.strategy import BuyAndHold
from tests.conftest import TOY_DAYS, toy_bars, toy_handler


def test_buy_and_hold_signals_once_fully_invested():
    data = toy_handler()
    strategy = BuyAndHold("AAA")
    signals = []
    while (event := data.update_bars()) is not None:
        signals += strategy.on_market(event, data)
    assert len(signals) == 1
    assert signals[0].date == TOY_DAYS[0]
    assert signals[0].symbol == "AAA"
    assert signals[0].target_weight == 1.0


def test_buy_and_hold_waits_until_the_stock_trades():
    # AAA only lists on the third day; BBB keeps the calendar going before that.
    data = toy_handler([*toy_bars("AAA", TOY_DAYS[2:]), *toy_bars("BBB")], ("AAA", "BBB"))
    strategy = BuyAndHold("AAA")
    signals = []
    while (event := data.update_bars()) is not None:
        signals += strategy.on_market(event, data)
    assert [s.date for s in signals] == [TOY_DAYS[2]]
