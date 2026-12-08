"""Tests for SimulatedExecutionHandler: next-bar-open fills, then Phase 4 slippage, fees and
whole shares."""

import pytest

from backtester.config import load_config
from backtester.costs import CostModel
from backtester.events import FillEvent, OrderEvent, Side
from backtester.execution import ExecutionSettings, SimulatedExecutionHandler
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


# ----- Phase 4: slippage, fees, whole shares ----------------------------------------------

FEES = CostModel(stt_rate=0.001, stamp_duty_rate=0.00015, dp_charge_per_sell=15.0)


def fill_one(order_side: Side, settings: ExecutionSettings, **size) -> FillEvent | None:
    """Place one order on day 0 and return its fill on day 1 (open 110), if any."""
    data = toy_handler()
    broker = SimulatedExecutionHandler(data, settings)
    day0 = data.update_bars()
    broker.on_order(OrderEvent(day0.date, "AAA", order_side, **size))
    fills = broker.on_market(data.update_bars())
    return fills[0] if fills else None


def test_slippage_makes_buys_dearer_and_sells_cheaper():
    s = ExecutionSettings(slippage_bps=50)  # 0.5%
    buy = fill_one(Side.BUY, s, notional=1100.0)
    sell = fill_one(Side.SELL, s, quantity=2.0)
    assert buy.fill_price == pytest.approx(110.0 * 1.005)
    assert sell.fill_price == pytest.approx(110.0 * 0.995)
    assert buy.quantity == pytest.approx(1100.0 / (110.0 * 1.005))
    assert buy.slippage == pytest.approx(buy.quantity * 0.55)
    assert sell.slippage == pytest.approx(2.0 * 0.55)


def test_fees_come_out_of_a_rupee_buy():
    fill = fill_one(Side.BUY, ExecutionSettings(costs=FEES), notional=11_000.0)
    # Fractional shares: the whole ₹11,000 is used, split between shares and fees.
    assert fill.gross_value + fill.commission == pytest.approx(11_000.0)
    assert fill.commission == pytest.approx(fill.gross_value * 0.00115)


def test_whole_share_buy_fits_shares_and_fees_in_the_budget():
    s = ExecutionSettings(costs=FEES, slippage_bps=10, whole_shares=True)
    fill = fill_one(Side.BUY, s, notional=11_000.0)
    price = 110.0 * 1.001
    # 99 shares cost 99 x 110.11 = 10,900.89 + fees 12.54 = 10,913.43; 100 would be 11,023.68.
    assert fill.quantity == 99
    assert fill.fill_price == pytest.approx(price)
    assert fill.commission == pytest.approx(99 * price * 0.00115)
    assert fill.gross_value + fill.commission <= 11_000.0


def test_whole_share_sell_rounds_down_and_pays_dp_charge():
    s = ExecutionSettings(costs=FEES, whole_shares=True)
    fill = fill_one(Side.SELL, s, quantity=7.9)
    assert fill.quantity == 7  # never sell a share we do not hold
    assert fill.commission == pytest.approx(7 * 110.0 * 0.001 + 15.0)  # STT + DP, no stamp


def test_order_too_small_for_one_share_does_not_trade():
    data = toy_handler()
    broker = SimulatedExecutionHandler(data, ExecutionSettings(whole_shares=True))
    day0 = data.update_bars()
    broker.on_order(OrderEvent(day0.date, "AAA", Side.BUY, notional=100.0))  # price 110
    assert broker.on_market(data.update_bars()) == []
    assert broker.pending_orders == []
    assert len(broker.unfilled_orders) == 1


def test_execution_settings_from_config():
    cfg = load_config("config/backtest.yaml")["execution"]
    s = ExecutionSettings.from_config(cfg)
    assert s.whole_shares is True
    assert s.slippage_bps >= 0


# ----- Phase 5: many stocks, sells first, buying power, ended stocks -----------------------


def two_stock_broker(settings: ExecutionSettings | None = None, gone_after: int | None = None):
    """AAA and BBB with toy prices (open on day 1 = 110). BBB optionally stops early."""
    bbb_days = TOY_DAYS if gone_after is None else TOY_DAYS[: gone_after + 1]
    bars = [*toy_bars("AAA"), *toy_bars("BBB", bbb_days)]
    data = toy_handler(bars, ("AAA", "BBB"))
    return data, SimulatedExecutionHandler(data, settings)


def test_sells_fill_before_buys_whatever_the_order_arrival():
    data, broker = two_stock_broker()
    day0 = data.update_bars()
    broker.on_order(OrderEvent(day0.date, "AAA", Side.BUY, notional=1100.0))
    broker.on_order(OrderEvent(day0.date, "BBB", Side.SELL, quantity=10.0))
    fills = broker.on_market(data.update_bars())
    assert [f.side for f in fills] == [Side.SELL, Side.BUY]


def test_buys_are_scaled_down_to_cash_plus_sell_proceeds():
    data, broker = two_stock_broker(ExecutionSettings(costs=FEES))
    day0 = data.update_bars()
    broker.on_order(OrderEvent(day0.date, "BBB", Side.SELL, quantity=10.0))
    broker.on_order(OrderEvent(day0.date, "AAA", Side.BUY, notional=3000.0))
    broker.on_order(OrderEvent(day0.date, "BBB", Side.BUY, notional=1000.0))
    sell, buy_a, buy_b = broker.on_market(data.update_bars(), buying_power=500.0)
    available = 500.0 + sell.gross_value - sell.commission  # 1100 - fees + 500
    spent_a = buy_a.gross_value + buy_a.commission
    spent_b = buy_b.gross_value + buy_b.commission
    assert spent_a + spent_b == pytest.approx(available, rel=1e-9)
    assert spent_a + spent_b <= available
    assert spent_a / spent_b == pytest.approx(3.0)  # both scaled by the same factor


def test_buys_within_buying_power_are_not_touched():
    data, broker = two_stock_broker()
    day0 = data.update_bars()
    broker.on_order(OrderEvent(day0.date, "AAA", Side.BUY, notional=1100.0))
    (fill,) = broker.on_market(data.update_bars(), buying_power=5000.0)
    assert fill.quantity == pytest.approx(10.0)


def test_no_cash_means_no_buy():
    data, broker = two_stock_broker()
    day0 = data.update_bars()
    broker.on_order(OrderEvent(day0.date, "AAA", Side.BUY, notional=1100.0))
    assert broker.on_market(data.update_bars(), buying_power=0.0) == []
    assert len(broker.unfilled_orders) == 1


def test_stock_whose_data_ended_sells_at_its_last_close_and_cancels_buys():
    s = ExecutionSettings(costs=FEES, slippage_bps=10)
    data, broker = two_stock_broker(s, gone_after=1)  # BBB's last bar is day 1 (close 115)
    data.update_bars()
    day1 = data.update_bars()
    broker.on_order(OrderEvent(day1.date, "BBB", Side.SELL, quantity=4.0))
    broker.on_order(OrderEvent(day1.date, "BBB", Side.BUY, notional=1000.0))
    (fill,) = broker.on_market(data.update_bars())  # day 2: BBB has no bar, data has ended
    assert (fill.date, fill.side, fill.quantity) == (TOY_DAYS[2], Side.SELL, 4.0)
    assert fill.fill_price == pytest.approx(115.0 * 0.999)  # last close, with slippage
    assert fill.commission == pytest.approx(4 * fill.fill_price * 0.001 + 15.0)
    assert [o.side for o in broker.cancelled_orders] == [Side.BUY]
    assert broker.pending_orders == []
