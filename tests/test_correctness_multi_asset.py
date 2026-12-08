"""Phase 5: the Phase 3 correctness checks, extended to many stocks and target portfolios.

Every test runs on three universes: a tidy synthetic one, a messy synthetic one (random gaps,
a late listing, a stock whose data stops, a stock that lists late AND stops, a gap right
after the first signal) and, when it is on disk, the real in-sample data. Most also run
frictionless and with realism on (fees, slippage, whole shares from config/backtest.yaml).

1. Equal-weight buy-and-hold matches a pandas calculation.
2. The books rebuild from the trade log, stock by stock.
3. Every fill is at the right price on the right day; sells fill before buys.
4. Per-rebalance turnover and costs add up to the totals.
5. An equal-weight portfolio behaves sensibly (identical stocks, weights after rebalancing,
   flat prices, a stock whose data stops, a stock that lists late).
6. Look-ahead: scrambling every stock's future changes nothing in the past.
"""

from bisect import bisect_right
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtester.backtest import Backtest
from backtester.data import DataHandler
from backtester.events import MarketEvent, Side, SignalEvent
from backtester.strategy import Strategy
from tests.engine_testkit import (
    CAPITAL,
    SETTINGS,
    RecordingEqualWeight,
    RotatingWeights,
    Universe,
    random_walk_prices,
    run_universe,
    synthetic_universes,
)

REBALANCE_EVERY = 21  # about a month of trading days; month-ends come in Phase 6

STRATEGIES = {
    "equal_weight": lambda u: RecordingEqualWeight(u.symbols, rebalance_every=REBALANCE_EVERY),
    "rotating_weights": lambda u: RotatingWeights(u.symbols, every=5),
}


def fills_frame(fills) -> pd.DataFrame:
    """The trade log as a DataFrame with signed share and cash flows."""
    sign = [1.0 if f.side is Side.BUY else -1.0 for f in fills]
    return pd.DataFrame(
        {
            "date": pd.to_datetime([f.date for f in fills]),
            "symbol": [f.symbol for f in fills],
            "shares": [s * f.quantity for s, f in zip(sign, fills, strict=True)],
            "cash": [-s * f.gross_value - f.commission for s, f in zip(sign, fills, strict=True)],
        }
    )


# ----- 1. equal-weight buy-and-hold vs pandas ------------------------------------------


def pandas_equal_weight_buy_and_hold(u: Universe) -> pd.Series:
    """Reference answer with pandas only (frictionless, fractional shares).

    On day 0 every stock with a bar gets CAPITAL / N; each one buys at the open of its own
    next bar (later if it has a gap) and is then worth shares x latest close. A stock that
    never trades again keeps its slice as cash. A stock whose data stops is sold at its last
    close, which is exactly what the carried-forward close already says it is worth.
    """
    opens, closes = u.wide("open"), u.wide("close")
    day0 = closes.index[0]
    initial = [s for s in u.symbols if not np.isnan(closes.loc[day0, s])]
    slice_ = CAPITAL / len(initial)
    total = pd.Series(0.0, index=closes.index)
    for s in initial:
        later = opens[s].iloc[1:].dropna()
        if later.empty:
            total += slice_
            continue
        fill_day = later.index[0]
        value = slice_ / later.iloc[0] * closes[s].ffill()
        total += value.where(closes.index >= fill_day, slice_)
    return total


def test_equal_weight_buy_and_hold_matches_pandas(universe: Universe):
    bt = run_universe(universe, RecordingEqualWeight(universe.symbols))
    actual = bt.portfolio.equity_frame()["total"]
    expected = pandas_equal_weight_buy_and_hold(universe)
    pd.testing.assert_series_equal(
        actual, expected, check_names=False, check_index=False, check_freq=False, rtol=1e-10
    )


# ----- 2. the books rebuild from the trade log -----------------------------------------


@pytest.mark.parametrize("realism", list(SETTINGS))
@pytest.mark.parametrize("strategy_name", list(STRATEGIES))
def test_books_rebuild_from_the_trade_log(universe: Universe, strategy_name: str, realism: str):
    bt = run_universe(universe, STRATEGIES[strategy_name](universe), settings=SETTINGS[realism])
    curve = bt.portfolio.equity_frame()
    fills = bt.portfolio.fills
    assert len(fills) > 50, "the strategy should trade enough to exercise the books"

    # 1. Day-end identity; no negative cash or holdings (long-only, no leverage).
    pd.testing.assert_series_equal(
        curve["total"], curve["cash"] + curve["holdings_value"], check_names=False, rtol=1e-12
    )
    assert (curve["cash"] >= 0).all()
    assert (curve["holdings_value"] >= 0).all()

    # 2. Rebuild cash and every stock's shares from the fills alone.
    cal = universe.window_calendar()
    log = fills_frame(fills)
    cash_flows = log.groupby("date")["cash"].sum().reindex(cal, fill_value=0.0)
    shares = (
        log.pivot_table(index="date", columns="symbol", values="shares", aggfunc="sum")
        .reindex(index=cal, columns=list(universe.symbols), fill_value=0.0)
        .fillna(0.0)
        .cumsum()
    )
    closes = universe.wide("close").ffill().fillna(0.0)
    expected_holdings = (shares * closes).sum(axis=1)
    expected_cash = CAPITAL + cash_flows.cumsum()
    for col, expected in [("cash", expected_cash), ("holdings_value", expected_holdings)]:
        pd.testing.assert_series_equal(
            curve[col], expected, check_names=False, check_index=False, rtol=1e-9, atol=1e-6
        )

    # 3. Final positions agree with the trade log; whole shares when realism is on.
    final = shares.iloc[-1]
    for symbol in universe.symbols:
        assert bt.portfolio.positions.get(symbol, 0.0) == pytest.approx(final[symbol], abs=1e-9)
    if SETTINGS[realism].whole_shares:
        assert all(float(f.quantity).is_integer() for f in fills)


# ----- 3. fill prices, fill days, sells before buys ------------------------------------


@pytest.mark.parametrize("realism", list(SETTINGS))
@pytest.mark.parametrize("strategy_name", list(STRATEGIES))
def test_fills_are_at_the_next_open_or_the_last_close(
    universe: Universe, strategy_name: str, realism: str
):
    settings = SETTINGS[realism]
    bt = run_universe(universe, STRATEGIES[strategy_name](universe), settings=settings)
    opens, closes = universe.wide("open"), universe.wide("close")
    bar_days = {s: [d.date() for d in closes[s].dropna().index] for s in universe.symbols}
    # For each stock, the days a fill is allowed on: its first bar after each of its orders.
    allowed: dict[str, set[date]] = {s: set() for s in universe.symbols}
    for o in bt.execution.orders:
        days = bar_days[o.symbol]
        i = bisect_right(days, o.date)
        if i < len(days):
            allowed[o.symbol].add(days[i])

    for fill in bt.portfolio.fills:
        days = bar_days[fill.symbol]
        if fill.date in allowed[fill.symbol]:
            # Normal fill: the first bar of that stock after one of its orders, at the open.
            open_price = opens.at[pd.Timestamp(fill.date), fill.symbol]
            assert fill.fill_price == settings.slipped_price(fill.side, open_price)
        else:
            # Otherwise the stock's data must have ended: only a sell, at its last close.
            assert fill.side is Side.SELL
            assert fill.date > days[-1]
            last_close = closes.at[pd.Timestamp(days[-1]), fill.symbol]
            assert fill.fill_price == settings.slipped_price(Side.SELL, last_close)
        assert fill.commission == pytest.approx(settings.costs.cost(fill.side, fill.gross_value))


@pytest.mark.parametrize("realism", list(SETTINGS))
def test_sells_come_before_buys_every_day(universe: Universe, realism: str):
    bt = run_universe(universe, RotatingWeights(universe.symbols), settings=SETTINGS[realism])
    last_bar = {s: c.dropna().index[-1].date() for s, c in universe.wide("close").items()}
    # Forced exits (stock's data has stopped) are ordered separately, after the day's
    # rebalance; they are not part of a rebalance, so leave them out of the order check.
    rebalance_orders = [o for o in bt.execution.orders if o.date <= last_bar[o.symbol]]
    for events in (bt.portfolio.fills, rebalance_orders):
        by_day: dict[date, list[Side]] = {}
        for e in events:
            by_day.setdefault(e.date, []).append(e.side)
        for sides in by_day.values():
            first_buy = sides.index(Side.BUY) if Side.BUY in sides else len(sides)
            assert Side.SELL not in sides[first_buy:]


# ----- 4. turnover and costs per rebalance ---------------------------------------------


@pytest.mark.parametrize("strategy_name", list(STRATEGIES))
def test_rebalance_records_add_up(universe: Universe, strategy_name: str):
    strategy = STRATEGIES[strategy_name](universe)
    bt = run_universe(universe, strategy, settings=SETTINGS["realistic"])
    p = bt.portfolio
    frame = p.rebalance_frame()
    assert len(frame) == len(strategy.signals)
    assert frame["commission"].sum() == pytest.approx(p.total_commission, rel=1e-12)
    assert frame["slippage"].sum() == pytest.approx(p.total_slippage, rel=1e-12)
    assert frame["fills"].sum() == len(p.fills)
    bought = sum(f.gross_value for f in p.fills if f.side is Side.BUY)
    sold = sum(f.gross_value for f in p.fills if f.side is Side.SELL)
    assert frame["bought"].sum() == pytest.approx(bought, rel=1e-12)
    assert frame["sold"].sum() == pytest.approx(sold, rel=1e-12)
    # The first rebalance invests from cash: buys only, so turnover is half the share of
    # equity invested (at most 50%).
    first = frame.iloc[0]
    assert first["sold"] == 0.0
    assert first["turnover"] == pytest.approx(first["bought"] / 2 / CAPITAL)
    assert 0.0 < first["turnover"] <= 0.5
    assert (frame["turnover"] >= 0).all()


# ----- 5. an equal-weight portfolio behaves sensibly -----------------------------------


def test_equal_weight_of_identical_stocks_is_buy_and_hold_of_one():
    """Five copies of the same stock: rebalancing among them must never trade again."""
    days = pd.bdate_range("2010-01-01", "2011-12-30", name="date")
    one = random_walk_prices("X", days, seed=7)
    copies = pd.concat([one.assign(symbol=s) for s in "VWXYZ"], ignore_index=True)
    u = Universe("copies", copies, days, tuple("VWXYZ"), days[0].date(), days[-1].date())
    bt = run_universe(u, RecordingEqualWeight(u.symbols, rebalance_every=REBALANCE_EVERY))
    assert len(bt.portfolio.fills) == 5  # one buy each, then nothing
    px = one.set_index("date")
    expected = (CAPITAL / px["open"].iloc[1] * px["close"]).where(px.index >= days[1], CAPITAL)
    pd.testing.assert_series_equal(
        bt.portfolio.equity_frame()["total"],
        expected,
        check_names=False,
        check_index=False,
        check_freq=False,
        rtol=1e-10,
    )


def test_equal_weight_is_close_to_equal_and_fully_invested_after_each_rebalance():
    u = synthetic_universes()["clean_universe"]
    strategy = RecordingEqualWeight(u.symbols, rebalance_every=REBALANCE_EVERY)
    bt = run_universe(u, strategy, settings=SETTINGS["realistic"])
    opens = u.wide("open")
    cal = list(u.window_calendar())
    for signal in strategy.signals:
        fill_day = cal[cal.index(pd.Timestamp(signal.date)) + 1]
        # Rebuild the book right after that morning's fills, valued at the open.
        fills = [f for f in bt.portfolio.fills if pd.Timestamp(f.date) <= fill_day]
        shares: dict[str, float] = {}
        cash = CAPITAL
        for f in fills:
            sign = 1.0 if f.side is Side.BUY else -1.0
            shares[f.symbol] = shares.get(f.symbol, 0.0) + sign * f.quantity
            cash -= sign * f.gross_value + f.commission
        values = {s: q * opens.loc[fill_day, s] for s, q in shares.items()}
        equity = cash + sum(values.values())
        assert 0 <= cash < 0.01 * equity  # nearly all invested
        for s in u.symbols:  # each about 1/5; the gap is the overnight move and rounding
            assert values[s] / equity == pytest.approx(1 / 5, abs=0.01)


@pytest.mark.parametrize("realism", list(SETTINGS))
def test_flat_prices_neither_make_money_nor_hide_costs(realism: str):
    days = pd.bdate_range("2010-01-01", "2010-12-31", name="date")
    end_early = days[days <= "2010-06-30"]
    flat = pd.concat(
        [
            pd.DataFrame(
                {"date": d, "symbol": s, "open": p, "high": p, "low": p, "close": p, "volume": 1.0}
            )
            for s, p, d in [("AAA", 100.0, days), ("BBB", 37.0, days), ("CCC", 512.0, end_early)]
        ],
        ignore_index=True,
    )
    u = Universe("flat", flat, days, ("AAA", "BBB", "CCC"), days[0].date(), days[-1].date())
    bt = run_universe(u, RotatingWeights(u.symbols), settings=SETTINGS[realism])
    p = bt.portfolio
    assert len(p.fills) > 50
    totals = p.equity_frame()["total"]
    if realism == "frictionless":
        assert totals.to_numpy() == pytest.approx(CAPITAL, rel=1e-12)
    else:
        lost = CAPITAL - totals.iloc[-1]
        assert lost == pytest.approx(p.total_commission + p.total_slippage, rel=1e-9)


@pytest.mark.parametrize("realism", list(SETTINGS))
def test_stock_whose_data_stops_is_sold_at_its_last_close_and_cash_waits(realism: str):
    u = synthetic_universes()["messy_universe"]
    settings = SETTINGS[realism]
    strategy = RecordingEqualWeight(u.symbols, rebalance_every=REBALANCE_EVERY)
    bt = run_universe(u, strategy, settings=settings)
    closes = u.wide("close")["CCC"].dropna()
    last_day = closes.index[-1].date()

    ccc = [f for f in bt.portfolio.fills if f.symbol == "CCC"]
    exit_fill = ccc[-1]
    assert exit_fill.side is Side.SELL and exit_fill.date > last_day
    assert exit_fill.fill_price == settings.slipped_price(Side.SELL, closes.iloc[-1])
    assert "CCC" not in bt.portfolio.positions

    # No buys of anything between the exit and the next rebalance's fills: the cash waits.
    next_signal = min(s.date for s in strategy.signals if s.date >= exit_fill.date)
    early_buys = [
        f
        for f in bt.portfolio.fills
        if f.side is Side.BUY and exit_fill.date <= f.date <= next_signal
    ]
    assert early_buys == []
    curve = bt.portfolio.equity_frame()
    cash_on_exit = curve.loc[pd.Timestamp(exit_fill.date), "cash"]
    assert cash_on_exit >= exit_fill.gross_value - exit_fill.commission - 1e-6
    # ...and after it, CCC never appears in a target portfolio again.
    assert all("CCC" not in s.weights for s in strategy.signals if s.date > last_day)


def test_stock_that_lists_late_joins_at_the_next_rebalance():
    u = synthetic_universes()["messy_universe"]
    strategy = RecordingEqualWeight(u.symbols, rebalance_every=REBALANCE_EVERY)
    bt = run_universe(u, strategy)
    listed = u.wide("close")["BBB"].dropna().index[0].date()
    first_target = min(s.date for s in strategy.signals if "BBB" in s.weights)
    assert first_target >= listed
    assert first_target == min(s.date for s in strategy.signals if s.date >= listed)
    assert min(f.date for f in bt.portfolio.fills if f.symbol == "BBB") > first_target


# ----- 6. look-ahead -------------------------------------------------------------------


class Spy(Strategy):
    """Records, for every stock each day, how many bars it could see and the latest date."""

    def __init__(self, symbols: tuple[str, ...]) -> None:
        self.symbols = symbols
        self.views: dict[str, list[tuple[date, int]]] = {s: [] for s in symbols}

    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        for s in self.symbols:
            bars = data.get_latest_bars(s, 10**9)
            assert not bars or bars[-1].date <= event.date
            self.views[s].append((event.date, len(bars)))
        return []


def test_every_stock_shows_exactly_the_past(universe: Universe):
    spy = Spy(universe.symbols)
    run_universe(universe, spy)
    closes = universe.wide("close")
    for s in universe.symbols:
        visible = closes[s].notna().cumsum()  # bars up to and including each day
        assert [n for _, n in spy.views[s]] == visible.astype(int).tolist()


def perturb_all_after(prices: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """Copy of ``prices`` with every stock's OHLC after ``cutoff`` scaled randomly."""
    out = prices.copy()
    later = out["date"] > pd.Timestamp(cutoff)
    factor = np.random.default_rng(0).uniform(0.5, 1.5, int(later.sum()))
    for col in ["open", "high", "low", "close"]:
        out.loc[later, col] = out.loc[later, col].to_numpy() * factor
    return out


def history(bt: Backtest, cutoff: date):
    signals = [s for s in bt.strategy.signals if s.date <= cutoff]
    orders = [o for o in bt.execution.orders if o.date <= cutoff]
    fills = [f for f in bt.portfolio.fills if f.date <= cutoff]
    equity = bt.portfolio.equity_frame().loc[: pd.Timestamp(cutoff)]
    return signals, orders, fills, equity


@pytest.mark.parametrize("realism", list(SETTINGS))
@pytest.mark.parametrize("strategy_name", list(STRATEGIES))
def test_past_is_unchanged_when_every_stocks_future_changes(
    universe: Universe, strategy_name: str, realism: str
):
    cal = universe.window_calendar()
    for q in (0.3, 0.7):
        cutoff = cal[int(len(cal) * q)].date()
        perturbed = perturb_all_after(universe.prices, cutoff)
        make = STRATEGIES[strategy_name]
        a = run_universe(universe, make(universe), settings=SETTINGS[realism])
        b = run_universe(universe, make(universe), prices=perturbed, settings=SETTINGS[realism])
        signals_a, orders_a, fills_a, equity_a = history(a, cutoff)
        signals_b, orders_b, fills_b, equity_b = history(b, cutoff)
        assert signals_a == signals_b
        assert orders_a == orders_b
        assert fills_a == fills_b
        pd.testing.assert_frame_equal(equity_a, equity_b, check_exact=True)
        # Sanity: the future really changed, so the check was not vacuous.
        after = pd.Timestamp(cutoff)
        total_a, total_b = a.portfolio.equity_frame()["total"], b.portfolio.equity_frame()["total"]
        assert not np.allclose(total_a[total_a.index > after], total_b[total_b.index > after])
