"""Tests for the delivery cost model, checked against numbers worked out by hand."""

import pytest

from backtester.config import load_config
from backtester.costs import CostModel
from backtester.events import Side

# Rates as in config/backtest.yaml, written out here so the hand calculations below are fixed
# even if the config's placeholder rates are later changed.
RATES = CostModel(
    brokerage_rate=0.001,
    brokerage_max=20.0,
    stt_rate=0.001,
    exchange_rate=0.0000307,
    sebi_rate=0.000001,
    stamp_duty_rate=0.00015,
    gst_rate=0.18,
    dp_charge_per_sell=15.34,
)


def test_buy_of_one_lakh_by_hand():
    b = RATES.breakdown(Side.BUY, 100_000.0)
    assert b.brokerage == pytest.approx(20.0)  # 0.1% = ₹100, capped at ₹20
    assert b.stt == pytest.approx(100.0)  # 0.1%
    assert b.exchange == pytest.approx(3.07)  # 0.00307%
    assert b.sebi == pytest.approx(0.10)  # ₹10 per crore
    assert b.stamp_duty == pytest.approx(15.0)  # 0.015%, buys only
    assert b.gst == pytest.approx(0.18 * (20 + 3.07 + 0.10))  # not on STT or stamp duty
    assert b.dp_charge == 0.0  # sells only
    assert b.total == pytest.approx(142.3406)


def test_sell_of_one_lakh_by_hand():
    b = RATES.breakdown(Side.SELL, 100_000.0)
    assert b.stamp_duty == 0.0
    assert b.dp_charge == pytest.approx(15.34)
    assert b.total == pytest.approx(20 + 100 + 3.07 + 0.10 + 4.1706 + 15.34)


def test_small_buy_is_under_the_brokerage_cap():
    b = RATES.breakdown(Side.BUY, 10_000.0)
    assert b.brokerage == pytest.approx(10.0)
    assert b.total == pytest.approx(10 + 10 + 0.307 + 0.01 + 1.5 + 0.18 * 10.317)


def test_default_model_is_free():
    assert CostModel().cost(Side.BUY, 1e6) == 0.0
    assert CostModel().cost(Side.SELL, 1e6) == 0.0


def test_zero_value_costs_nothing():
    assert RATES.cost(Side.SELL, 0.0) == 0.0


@pytest.mark.parametrize("budget", [500.0, 10_000.0, 19_999.0, 25_000.0, 1e6, 3.7e7])
def test_max_buy_value_spends_the_budget_exactly(budget):
    value = RATES.max_buy_value(budget)
    assert value + RATES.cost(Side.BUY, value) == pytest.approx(budget, rel=1e-12)


@pytest.mark.parametrize(
    ("budget", "price"), [(1e6, 2_437.55), (1e6, 13.2), (10_000.0, 2_000.0), (2_100.0, 2_000.0)]
)
def test_max_buy_shares_is_the_largest_affordable_whole_number(budget, price):
    n = RATES.max_buy_shares(budget, price)
    assert isinstance(n, int)
    assert n * price + RATES.cost(Side.BUY, n * price) <= budget
    more = n + 1
    assert more * price + RATES.cost(Side.BUY, more * price) > budget


def test_cannot_afford_one_share():
    assert RATES.max_buy_shares(1_000.0, 2_000.0) == 0


def test_negative_rate_rejected():
    with pytest.raises(ValueError):
        CostModel(stt_rate=-0.001)


def test_config_costs_load_and_typos_are_caught():
    cfg = load_config("config/backtest.yaml")["execution"]["costs"]
    # Only that it loads: the real rates are placeholders and may change without breaking tests.
    assert CostModel.from_config(cfg).cost(Side.BUY, 100_000.0) > 0
    with pytest.raises(ValueError, match="unknown"):
        CostModel.from_config({**cfg, "stt": 0.001})
    with pytest.raises(ValueError, match="missing"):
        CostModel.from_config({k: v for k, v in cfg.items() if k != "gst_rate"})
