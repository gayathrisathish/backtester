"""Phase 3, test 3: cash and positions always reconcile (no money from nowhere).

The engine's books are rebuilt independently from its trade log with pandas, and compared
day by day: cash = starting capital + every cash flow so far; shares = every share bought
minus every share sold; holdings = shares x latest close. Strategies that trade often, in
partial sizes, are used so that buys, partial sells and full exits are all exercised.

Phase 4: every test runs both frictionless and with realism on (fees, slippage, whole shares
from config/backtest.yaml), so the books must also account for every rupee of fees.
"""

import pandas as pd
import pytest

from backtester.events import Side
from tests.engine_testkit import (
    CAPITAL,
    SETTINGS,
    CyclingWeights,
    Dataset,
    RecordingStrategy,
    UpDayFraction,
    run_engine,
)

STRATEGIES = {"up_day_fraction": UpDayFraction, "cycling_weights": CyclingWeights}


def fills_frame(fills) -> pd.DataFrame:
    """The trade log as a DataFrame with signed share and cash flows."""
    sign = [1.0 if f.side is Side.BUY else -1.0 for f in fills]
    return pd.DataFrame(
        {
            "date": pd.to_datetime([f.date for f in fills]),
            "shares": [s * f.quantity for s, f in zip(sign, fills, strict=True)],
            "cash": [-s * f.gross_value - f.commission for s, f in zip(sign, fills, strict=True)],
        }
    )


@pytest.mark.parametrize("realism", list(SETTINGS))
@pytest.mark.parametrize("strategy_name", list(STRATEGIES))
def test_books_rebuild_from_the_trade_log(dataset: Dataset, strategy_name: str, realism: str):
    strategy: RecordingStrategy = STRATEGIES[strategy_name](dataset.symbol)
    bt = run_engine(dataset, strategy, settings=SETTINGS[realism])
    curve = bt.portfolio.equity_frame()
    fills = bt.portfolio.fills
    assert len(fills) > 10, "the strategy should trade enough to exercise the books"

    # 1. The day-end identity, and no negative cash or holdings (long-only, no leverage).
    pd.testing.assert_series_equal(
        curve["total"], curve["cash"] + curve["holdings_value"], check_names=False, rtol=1e-12
    )
    assert (curve["cash"] >= 0).all()
    assert (curve["holdings_value"] >= 0).all()

    # 2. Rebuild cash and shares from the fills alone.
    cal = dataset.window_calendar()
    flows = fills_frame(fills).groupby("date")[["shares", "cash"]].sum().reindex(cal, fill_value=0)
    expected_cash = CAPITAL + flows["cash"].cumsum()
    expected_shares = flows["shares"].cumsum()
    close = dataset.stock_bars()["close"].reindex(cal).ffill().fillna(0.0)
    expected_holdings = expected_shares * close

    # atol: the portfolio rounds float dust like -1e-10 rupees of cash to exactly zero.
    for col, expected in [("cash", expected_cash), ("holdings_value", expected_holdings)]:
        pd.testing.assert_series_equal(
            curve[col], expected, check_names=False, check_index=False, rtol=1e-9, atol=1e-6
        )

    # 3. Final positions agree with the trade log.
    final_shares = expected_shares.iloc[-1]
    assert bt.portfolio.positions.get(dataset.symbol, 0.0) == pytest.approx(final_shares, abs=1e-9)

    # 4. With whole shares on, every holding is a whole number of shares.
    if SETTINGS[realism].whole_shares:
        assert all(float(f.quantity).is_integer() for f in fills)


@pytest.mark.parametrize("realism", list(SETTINGS))
@pytest.mark.parametrize("strategy_name", list(STRATEGIES))
def test_every_fill_is_at_the_open_of_the_bar_after_a_signal(
    dataset: Dataset, strategy_name: str, realism: str
):
    strategy: RecordingStrategy = STRATEGIES[strategy_name](dataset.symbol)
    settings = SETTINGS[realism]
    bt = run_engine(dataset, strategy, settings=settings)
    px = dataset.stock_bars()
    stock_days = [d.date() for d in px.index]
    next_bar = dict(zip(stock_days, stock_days[1:], strict=False))
    allowed_fill_days = {next_bar[s.date] for s in strategy.signals if s.date in next_bar}

    for fill in bt.portfolio.fills:
        assert fill.date in allowed_fill_days
        open_price = px.loc[pd.Timestamp(fill.date), "open"]
        assert fill.fill_price == settings.slipped_price(fill.side, open_price)
        assert fill.commission == pytest.approx(settings.costs.cost(fill.side, fill.gross_value))


def test_flat_prices_mean_flat_equity():
    """If prices never move and trading is free, trading must neither make nor lose money."""
    days = pd.bdate_range("2010-01-01", "2010-12-31", name="date")
    flat = pd.DataFrame(
        {
            "date": days,
            "symbol": "AAA",
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 1.0,
        }
    )
    ds = Dataset("flat", flat, days, "AAA", days[0].date(), days[-1].date())
    bt = run_engine(ds, CyclingWeights("AAA"))
    assert len(bt.portfolio.fills) > 100
    totals = bt.portfolio.equity_frame()["total"]
    assert totals.to_numpy() == pytest.approx(CAPITAL, rel=1e-12)


def test_flat_prices_lose_exactly_the_costs():
    """With costs on and prices that never move, every rupee lost is a fee or slippage."""
    days = pd.bdate_range("2010-01-01", "2010-12-31", name="date")
    flat = pd.DataFrame(
        {
            "date": days,
            "symbol": "AAA",
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 1.0,
        }
    )
    ds = Dataset("flat", flat, days, "AAA", days[0].date(), days[-1].date())
    bt = run_engine(ds, CyclingWeights("AAA"), settings=SETTINGS["realistic"])
    p = bt.portfolio
    assert len(p.fills) > 100
    assert p.total_commission > 0 and p.total_slippage > 0
    lost = CAPITAL - p.equity_frame()["total"].iloc[-1]
    assert lost == pytest.approx(p.total_commission + p.total_slippage, rel=1e-9)
