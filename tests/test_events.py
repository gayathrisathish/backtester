"""Tests for the event dataclasses: immutability and input validation."""

from dataclasses import FrozenInstanceError
from datetime import date

import pytest

from backtester.events import FillEvent, MarketEvent, OrderEvent, Side, SignalEvent

D = date(2010, 1, 4)


def test_events_are_frozen():
    event = MarketEvent(D)
    with pytest.raises(FrozenInstanceError):
        event.date = date(2010, 1, 5)  # type: ignore[misc]


@pytest.mark.parametrize("weight", [-0.1, 1.5])
def test_signal_rejects_shorts_and_leverage(weight):
    with pytest.raises(ValueError):
        SignalEvent(D, {"AAA": weight})


def test_signal_accepts_bounds():
    assert SignalEvent(D, {"AAA": 0.0}).weight("AAA") == 0.0
    assert SignalEvent(D, {"AAA": 1.0}).weight("AAA") == 1.0


def test_signal_weights_must_not_add_up_to_leverage():
    with pytest.raises(ValueError, match="sum"):
        SignalEvent(D, {"AAA": 0.6, "BBB": 0.6})
    # Float rounding just above 1 is fine: 10 x 0.1 = 1.0000000000000002.
    SignalEvent(D, {f"S{i}": 0.1 for i in range(10)})


def test_signal_is_a_whole_portfolio_and_cannot_be_changed():
    weights = {"AAA": 0.5}
    signal = SignalEvent(D, weights)
    assert signal.weight("BBB") == 0.0  # not listed means target 0
    weights["AAA"] = 1.0  # changing the strategy's dict afterwards...
    assert signal.weight("AAA") == 0.5  # ...does not change the signal
    with pytest.raises(TypeError):
        signal.weights["AAA"] = 1.0  # type: ignore[index]


def test_order_needs_exactly_one_size():
    with pytest.raises(ValueError):
        OrderEvent(D, "AAA", Side.BUY)
    with pytest.raises(ValueError):
        OrderEvent(D, "AAA", Side.BUY, notional=100.0, quantity=1.0)


@pytest.mark.parametrize("kwargs", [{"notional": 0.0}, {"quantity": -1.0}])
def test_order_size_must_be_positive(kwargs):
    with pytest.raises(ValueError):
        OrderEvent(D, "AAA", Side.BUY, **kwargs)


def test_fill_validation_and_value():
    fill = FillEvent(D, "AAA", Side.BUY, quantity=2.0, fill_price=50.0)
    assert fill.gross_value == 100.0
    assert fill.commission == 0.0
    for bad in [
        {"quantity": 0.0, "fill_price": 50.0},
        {"quantity": 1.0, "fill_price": 0.0},
        {"quantity": 1.0, "fill_price": 50.0, "commission": -1.0},
    ]:
        with pytest.raises(ValueError):
            FillEvent(D, "AAA", Side.BUY, **bad)
