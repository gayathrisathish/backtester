"""Tests for the strategies: buy-and-hold and equal weight."""

import pytest

from backtester.strategy import BuyAndHold, EqualWeight
from tests.conftest import TOY_DAYS, toy_bars, toy_handler


def test_buy_and_hold_signals_once_fully_invested():
    data = toy_handler()
    strategy = BuyAndHold("AAA")
    signals = []
    while (event := data.update_bars()) is not None:
        signals += strategy.on_market(event, data)
    assert len(signals) == 1
    assert signals[0].date == TOY_DAYS[0]
    assert dict(signals[0].weights) == {"AAA": 1.0}


def test_buy_and_hold_waits_until_the_stock_trades():
    # AAA only lists on the third day; BBB keeps the calendar going before that.
    data = toy_handler([*toy_bars("AAA", TOY_DAYS[2:]), *toy_bars("BBB")], ("AAA", "BBB"))
    strategy = BuyAndHold("AAA")
    signals = []
    while (event := data.update_bars()) is not None:
        signals += strategy.on_market(event, data)
    assert [s.date for s in signals] == [TOY_DAYS[2]]


# ----- Phase 5: equal weight ----------------------------------------------------------------


def run_strategy(strategy, data):
    signals = []
    while (event := data.update_bars()) is not None:
        signals += strategy.on_market(event, data)
    return signals


def test_equal_weight_buy_once_uses_stocks_listed_on_day_one():
    data = toy_handler(
        [*toy_bars("AAA"), *toy_bars("BBB"), *toy_bars("NEW", TOY_DAYS[3:])], ("AAA", "BBB", "NEW")
    )
    (signal,) = run_strategy(EqualWeight(["AAA", "BBB", "NEW"]), data)
    assert signal.date == TOY_DAYS[0]
    assert dict(signal.weights) == {"AAA": 0.5, "BBB": 0.5}


def test_equal_weight_rebalance_picks_up_new_and_drops_ended_stocks():
    bars = [*toy_bars("AAA"), *toy_bars("GONE", TOY_DAYS[:2]), *toy_bars("NEW", TOY_DAYS[2:])]
    data = toy_handler(bars, ("AAA", "GONE", "NEW"))
    signals = run_strategy(EqualWeight(["AAA", "GONE", "NEW"], rebalance_every=2), data)
    assert [s.date for s in signals] == [TOY_DAYS[0], TOY_DAYS[2], TOY_DAYS[4]]
    assert dict(signals[0].weights) == {"AAA": 0.5, "GONE": 0.5}
    assert dict(signals[1].weights) == {"AAA": 0.5, "NEW": 0.5}


def test_equal_weight_rejects_bad_settings():
    with pytest.raises(ValueError):
        EqualWeight([])
    with pytest.raises(ValueError):
        EqualWeight(["AAA"], rebalance_every=0)
    with pytest.raises(ValueError):
        EqualWeight(["AAA"], rebalance_every=2, rebalance_dates=[TOY_DAYS[1]])


def test_equal_weight_rebalances_on_given_dates():
    # Phase 7 benchmark: only on the listed dates (the momentum signal dates), not on day one.
    data = toy_handler([*toy_bars("AAA"), *toy_bars("NEW", TOY_DAYS[2:])], ("AAA", "NEW"))
    strategy = EqualWeight(["AAA", "NEW"], rebalance_dates=[TOY_DAYS[1], TOY_DAYS[3]])
    signals = run_strategy(strategy, data)
    assert [s.date for s in signals] == [TOY_DAYS[1], TOY_DAYS[3]]
    assert dict(signals[0].weights) == {"AAA": 1.0}
    assert dict(signals[1].weights) == {"AAA": 0.5, "NEW": 0.5}
