"""Phase 3, test 2: no component can see the future.

Two complementary checks:

1. Spy: a strategy records what the DataHandler shows it each day. It must be exactly the
   bars up to today: nothing later, and nothing missing.
2. Perturbation: rerun the backtest with every price after a cutoff date scrambled. If the
   engine never looks ahead, everything up to the cutoff (signals, orders, fills, equity)
   is bit-for-bit identical. This covers the whole engine, not just the DataHandler: a
   portfolio sizing or valuing with a future price, or a broker filling early, breaks it.
   Orders are compared, not just fills, because an order decided on the cutoff day only
   fills after it, so a leak in order sizing would not show up in the fills.

Phase 4: the perturbation test also runs with realism on (fees, slippage, whole shares), since
sizing whole-share buys around fees is new code that could, in principle, peek ahead.

A deliberately cheating strategy is run as a positive control, to prove the perturbation
test actually catches look-ahead rather than passing trivially.
"""

from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtester.backtest import Backtest
from backtester.data import DataHandler
from backtester.events import MarketEvent, SignalEvent
from backtester.strategy import BuyAndHold, Strategy
from tests.engine_testkit import (
    SETTINGS,
    CyclingWeights,
    Dataset,
    PeekingStrategy,
    UpDayFraction,
    run_engine,
)

StrategyFactory = Callable[[Dataset, pd.DataFrame], Strategy]

HONEST: dict[str, StrategyFactory] = {
    "buy_and_hold": lambda ds, prices: BuyAndHold(ds.symbol),
    "up_day_fraction": lambda ds, prices: UpDayFraction(ds.symbol),
    "cycling_weights": lambda ds, prices: CyclingWeights(ds.symbol),
}


class Spy(Strategy):
    """Records, for each day, how many bars it could see and the latest bar's date."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.views: list[tuple[date, int, date | None]] = []

    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        bars = data.get_latest_bars(self.symbol, 10**9)  # ask for "everything"
        self.views.append((event.date, len(bars), bars[-1].date if bars else None))
        return []


def test_strategy_sees_exactly_the_past(dataset: Dataset):
    spy = Spy(dataset.symbol)
    run_engine(dataset, spy)
    stock_dates = dataset.stock_bars().index
    assert [v[0] for v in spy.views] == [d.date() for d in dataset.window_calendar()]
    for today, n_visible, latest in spy.views:
        assert latest is None or latest <= today
        # Bars are unique and all <= today, so the right count means exactly the past.
        assert n_visible == stock_dates.searchsorted(pd.Timestamp(today), side="right")


def perturb_after(prices: pd.DataFrame, symbol: str, cutoff: date) -> pd.DataFrame:
    """Copy of ``prices`` with every OHLC value after ``cutoff`` scaled by a random factor."""
    out = prices.copy()
    later = (out["symbol"] == symbol) & (out["date"] > pd.Timestamp(cutoff))
    factor = np.random.default_rng(0).uniform(0.5, 1.5, int(later.sum()))
    for col in ["open", "high", "low", "close"]:
        out.loc[later, col] = out.loc[later, col].to_numpy() * factor
    return out


def history(bt: Backtest, cutoff: date):
    """Everything the engine produced up to and including ``cutoff``."""
    signals = [s for s in getattr(bt.strategy, "signals", []) if s.date <= cutoff]
    orders = [o for o in bt.execution.orders if o.date <= cutoff]
    fills = [f for f in bt.portfolio.fills if f.date <= cutoff]
    equity = bt.portfolio.equity_frame().loc[: pd.Timestamp(cutoff)]
    return signals, orders, fills, equity


def run_with_and_without_perturbation(
    ds: Dataset, make: StrategyFactory, cutoff: date, realism: str = "frictionless"
) -> tuple[Backtest, Backtest]:
    perturbed = perturb_after(ds.prices, ds.symbol, cutoff)
    settings = SETTINGS[realism]
    original_run = run_engine(ds, make(ds, ds.prices), settings=settings)
    perturbed_run = run_engine(ds, make(ds, perturbed), prices=perturbed, settings=settings)
    return original_run, perturbed_run


def cutoffs(ds: Dataset) -> list[date]:
    cal = ds.window_calendar()
    return [cal[int(len(cal) * q)].date() for q in (0.25, 0.5, 0.75)]


@pytest.mark.parametrize("realism", list(SETTINGS))
@pytest.mark.parametrize("strategy_name", list(HONEST))
def test_past_is_unchanged_when_the_future_changes(
    dataset: Dataset, strategy_name: str, realism: str
):
    for cutoff in cutoffs(dataset):
        a, b = run_with_and_without_perturbation(dataset, HONEST[strategy_name], cutoff, realism)
        signals_a, orders_a, fills_a, equity_a = history(a, cutoff)
        signals_b, orders_b, fills_b, equity_b = history(b, cutoff)
        assert signals_a == signals_b
        assert orders_a == orders_b
        assert fills_a == fills_b
        pd.testing.assert_frame_equal(equity_a, equity_b, check_exact=True)

        # Sanity: the perturbation really did change the future, so the check was not vacuous.
        after = pd.Timestamp(cutoff)
        total_a = a.portfolio.equity_frame()["total"]
        total_b = b.portfolio.equity_frame()["total"]
        assert not np.allclose(total_a[total_a.index > after], total_b[total_b.index > after])


def test_perturbation_test_catches_a_cheating_strategy(dataset: Dataset):
    """Positive control: a strategy that reads tomorrow's close must be caught."""

    def cheat(ds: Dataset, prices: pd.DataFrame) -> Strategy:
        return PeekingStrategy(ds.symbol, prices)

    for cutoff in cutoffs(dataset):
        a, b = run_with_and_without_perturbation(dataset, cheat, cutoff)
        signals_a, *_ = history(a, cutoff)
        signals_b, *_ = history(b, cutoff)
        assert signals_a != signals_b
