"""Phase 6: the 12-1 cross-sectional momentum strategy.

1. Month-end dates come from the trading calendar (holidays, the unknown final month).
2. The warm-up history is visible but never replayed (no trades before `start`).
3. Momentum scores, eligibility and picks match an independent pandas calculation on every
   month-end, on synthetic universes and (when on disk) the real in-sample data.
4. The skip month really is skipped.
5. Eligibility rules, one at a time.
6. Signals happen only on month-ends and fill at the next open.
7. Look-ahead: scrambling every stock's future changes no past score, signal, order or fill.
8. The config file builds the strategy with the spec's values.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtester.backtest import Backtest
from backtester.config import load_config, repo_path
from backtester.data import HistoricDataHandler
from backtester.portfolio import Portfolio
from backtester.strategy import CrossSectionalMomentum, month_end_dates
from tests.engine_testkit import CAPITAL, SETTINGS, RecordingExecution, random_walk_prices

# ----- universes -----------------------------------------------------------------------


@dataclass(frozen=True)
class MomentumUniverse:
    """Prices, calendar and dates for one momentum test universe."""

    name: str
    prices: pd.DataFrame
    calendar: list[date]  # warm-up start through end
    symbols: tuple[str, ...]
    warmup: date
    start: date
    end: date


def synthetic_universes() -> dict[str, MomentumUniverse]:
    """A tidy 15-stock universe, and a messy one with every awkward eligibility case."""
    days = pd.bdate_range("2009-01-01", "2011-12-30", name="date")
    # A few market-wide holidays, two of them on what would be a month's last weekday.
    days = days.drop(pd.DatetimeIndex(["2009-04-30", "2010-03-01", "2010-09-30"]))
    cal = [d.date() for d in days]
    warmup, start, end = date(2009, 1, 1), date(2010, 1, 1), date(2011, 12, 30)

    tidy_syms = tuple(f"S{i:02d}" for i in range(15))
    tidy = pd.concat(
        [random_walk_prices(s, days, seed=100 + i) for i, s in enumerate(tidy_syms)],
        ignore_index=True,
    )

    messy_parts = [random_walk_prices(f"M{i:02d}", days, seed=200 + i) for i in range(10)]
    gappy = random_walk_prices("GAPPY", days, seed=300, gap_prob=0.03)  # a few random gaps
    holey = random_walk_prices("HOLEY", days, seed=301)
    # A 3-week hole in mid-2010: ineligible while it is inside the lookback, fine again after.
    holey = holey[~holey["date"].between("2010-06-01", "2010-06-21")]
    late = random_walk_prices("LATE", days[days >= "2009-09-01"], seed=302)  # lists in warm-up
    later = random_walk_prices("LATER", days[days >= "2010-08-02"], seed=303)  # lists mid-run
    gone = random_walk_prices("GONE", days[days <= "2010-10-15"], seed=304)  # data stops
    # No bar on the 2010-05-31 month-end itself.
    skips_me = random_walk_prices("NOME", days, seed=305)
    skips_me = skips_me[skips_me["date"] != "2010-05-31"]
    messy = pd.concat([*messy_parts, gappy, holey, late, later, gone, skips_me], ignore_index=True)
    messy_syms = tuple(sorted(messy["symbol"].unique()))

    return {
        u.name: u
        for u in [
            MomentumUniverse("tidy", tidy, cal, tidy_syms, warmup, start, end),
            MomentumUniverse("messy", messy, cal, messy_syms, warmup, start, end),
        ]
    }


def real_universe() -> MomentumUniverse:
    """The cleaned real data, warm-up through the in-sample end, or skip."""
    cfg = load_config("config/backtest.yaml")
    paths = load_config(cfg["data_config"])["paths"]
    prices_path, cal_path = repo_path(paths["clean_prices"]), repo_path(paths["calendar"])
    if not (prices_path.exists() and cal_path.exists()):
        pytest.skip("real data not found in data/clean/ (run the Phase 1 scripts)")
    warmup = date.fromisoformat(str(cfg["warmup_start"]))
    start = date.fromisoformat(str(cfg["start"]))
    end = date.fromisoformat(str(cfg["end"]))
    assert end <= date.fromisoformat(str(cfg["in_sample_end"])), "never touch out-of-sample"
    window = [("date", ">=", pd.Timestamp(warmup)), ("date", "<=", pd.Timestamp(end))]
    prices = pd.read_parquet(prices_path, filters=window)
    prices["date"] = pd.to_datetime(prices["date"])
    cal = [d.date() for d in pd.DatetimeIndex(pd.read_parquet(cal_path, filters=window)["date"])]
    symbols = tuple(sorted(prices["symbol"].unique()))
    return MomentumUniverse("real", prices, cal, symbols, warmup, start, end)


@pytest.fixture(params=["tidy", "messy", "real"])
def universe(request) -> MomentumUniverse:
    if request.param == "real":
        return real_universe()
    return synthetic_universes()[request.param]


# ----- helpers -------------------------------------------------------------------------


class RecordingMomentum(CrossSectionalMomentum):
    """The real strategy, plus a log of every signal it emitted."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.signals = []

    def on_market(self, event, data):
        out = super().on_market(event, data)
        self.signals += out
        return out


def make_strategy(u: MomentumUniverse, **overrides) -> RecordingMomentum:
    params = {"lookback_months": 12, "skip_months": 1, "top_n": 10, "max_missing_days": 5}
    params.update(overrides)
    return RecordingMomentum(u.symbols, u.calendar, **params)


def run(
    u: MomentumUniverse,
    strategy: CrossSectionalMomentum,
    prices: pd.DataFrame | None = None,
    realism: str = "frictionless",
) -> Backtest:
    data = HistoricDataHandler.from_frame(
        u.prices if prices is None else prices, u.calendar, u.symbols, u.start, u.end, u.warmup
    )
    bt = Backtest(
        data, strategy, Portfolio(data, CAPITAL), RecordingExecution(data, SETTINGS[realism])
    )
    bt.run()
    return bt


def reference_scores(
    u: MomentumUniverse, lookback: int, skip: int, max_missing: int
) -> dict[date, dict[str, float]]:
    """Independent pandas version of the signal: whole-table arithmetic, no event loop.

    Written differently from the strategy on purpose (pivot + forward-fill instead of
    walking bars), so a shared mistake is unlikely.
    """
    cal = pd.DatetimeIndex(pd.to_datetime(u.calendar))
    close = (
        u.prices[u.prices["symbol"].isin(u.symbols)]
        .pivot(index="date", columns="symbol", values="close")
        .reindex(index=cal, columns=list(u.symbols))
    )
    present = close.notna()
    asof = close.ffill()  # last close on or before each day
    month_ends = cal.to_series().groupby(cal.to_period("M")).max()
    month_ends = pd.DatetimeIndex(month_ends[month_ends != cal[-1]])  # final month unknown

    out: dict[date, dict[str, float]] = {}
    for i in range(lookback, len(month_ends)):
        t, t0, t1 = month_ends[i], month_ends[i - lookback], month_ends[i - skip]
        if t < pd.Timestamp(u.start):
            continue  # warm-up month-ends are never replayed
        in_window = (cal >= t0) & (cal <= t)
        missing = in_window.sum() - present.loc[in_window].sum()
        ok = present.loc[t] & asof.loc[t0].notna() & (missing <= max_missing)
        mom = asof.loc[t1] / asof.loc[t0] - 1.0
        out[t.date()] = {s: float(v) for s, v in mom[ok].items()}
    return out


# ----- 1. month-end dates --------------------------------------------------------------


def test_month_ends_follow_the_calendar_including_holidays():
    cal = [
        date(2010, 1, 28),
        date(2010, 1, 29),  # Friday: January's last trading day
        date(2010, 2, 1),
        date(2010, 2, 25),  # 26th a holiday: February's last trading day
        date(2010, 3, 1),
        date(2010, 3, 2),
    ]
    assert month_end_dates(cal) == [date(2010, 1, 29), date(2010, 2, 25)]


def test_final_calendar_day_is_never_a_month_end():
    # Without tomorrow's date we cannot know the month is over (and could not trade anyway).
    assert month_end_dates([date(2010, 1, 28), date(2010, 1, 29)]) == []
    assert month_end_dates([]) == []


def test_month_ends_ignore_order_and_duplicates():
    cal = [date(2010, 2, 1), date(2010, 1, 29), date(2010, 1, 29)]
    assert month_end_dates(cal) == [date(2010, 1, 29)]


# ----- 2. warm-up ----------------------------------------------------------------------


def test_warmup_history_is_visible_but_never_replayed():
    u = synthetic_universes()["tidy"]
    data = HistoricDataHandler.from_frame(u.prices, u.calendar, u.symbols, u.start, u.end, u.warmup)
    assert data.get_latest_bars("S00", 10_000) == []  # nothing before the first day
    first = data.update_bars()
    assert first.date == min(d for d in u.calendar if d >= u.start)
    bars = data.get_latest_bars("S00", 10_000)
    assert bars[0].date == u.calendar[0]  # 2009 history is there
    assert bars[-1].date == first.date


def test_warmup_must_not_start_after_start():
    u = synthetic_universes()["tidy"]
    with pytest.raises(ValueError, match="history_start"):
        HistoricDataHandler.from_frame(
            u.prices, u.calendar, u.symbols, u.start, u.end, date(2010, 2, 1)
        )


def test_no_trades_before_start_and_first_signal_on_first_full_lookback(universe):
    bt = run(universe, make_strategy(universe))
    equity = bt.portfolio.equity_frame()
    assert equity.index[0] >= pd.Timestamp(universe.start)
    assert min(f.date for f in bt.portfolio.fills) > universe.start
    # January of the first trading year is the first month-end with 12 months behind it
    # (the warm-up starts in January the year before).
    first = bt.strategy.signals[0].date
    assert (first.year, first.month) == (universe.start.year, universe.start.month)


# ----- 3. matches pandas ---------------------------------------------------------------


@pytest.mark.parametrize("lookback, skip, top_n", [(12, 1, 10), (6, 1, 5), (9, 0, 3)])
def test_scores_and_picks_match_pandas(universe, lookback, skip, top_n):
    strategy = make_strategy(universe, lookback_months=lookback, skip_months=skip, top_n=top_n)
    run(universe, strategy)
    expected = reference_scores(universe, lookback, skip, max_missing=5)

    assert list(strategy.scores) == list(expected)
    for d, exp in expected.items():
        got = strategy.scores[d]
        assert got.keys() == exp.keys(), d
        assert np.allclose([got[s] for s in exp], list(exp.values()), rtol=1e-12), d

    for signal in strategy.signals:
        exp = expected[signal.date]
        top = sorted(exp, key=lambda s: (-exp[s], s))[:top_n]
        assert set(signal.weights) == set(top)
        assert all(w == pytest.approx(1 / len(top)) for w in signal.weights.values())


def test_messy_universe_really_exercises_eligibility():
    """Guard against the messy cases silently never mattering (checked on the reference)."""
    u = synthetic_universes()["messy"]
    eligible = {d: set(s) for d, s in reference_scores(u, 12, 1, 5).items()}

    def months(symbol):
        return [d for d, names in eligible.items() if symbol in names]

    # Late listers become eligible once a full 12 months of history exists, not before.
    assert months("LATE")[0] == date(2010, 9, 29)  # lists 2009-09-01; Sep 30 holiday
    assert months("LATER")[0] == date(2011, 8, 31)  # lists 2010-08-02
    # The 3-week hole blocks HOLEY while it sits inside the lookback window, then clears.
    assert date(2010, 7, 30) not in months("HOLEY")
    assert date(2011, 6, 30) in months("HOLEY")
    # Data stops mid-October 2010: last eligible at the September month-end.
    assert months("GONE")[-1] == date(2010, 9, 29)
    # No bar on the signal day itself.
    assert date(2010, 5, 31) not in months("NOME")
    assert date(2010, 6, 30) in months("NOME")
    # Random gaps push GAPPY in and out over time.
    assert 0 < len(months("GAPPY")) < len(eligible)


# ----- 4. skip month -------------------------------------------------------------------


def two_stock_universe() -> MomentumUniverse:
    """STEADY rises through months -12..-1 then goes flat; JUMP is flat, then +50% last month.

    Calendar: Jan 2009 to mid-Feb 2010, so the one signal is at the end of January 2010.
    """
    days = pd.bdate_range("2009-01-01", "2010-02-12", name="date")
    me_dec = pd.Timestamp("2009-12-31")
    me_jan09 = pd.Timestamp("2009-01-30")
    t = np.arange(len(days))
    after_start = days > me_jan09
    steady = np.where(
        days <= me_dec,
        100 * np.exp(0.30 * np.clip((days - me_jan09).days, 0, None) / (me_dec - me_jan09).days),
        np.nan,
    )
    steady = pd.Series(steady, index=days).ffill().to_numpy()
    jump = np.where(days > me_dec, 150.0, 100.0)
    assert after_start.any() and len(t)

    def frame(sym, close):
        return pd.DataFrame(
            {
                "date": days,
                "symbol": sym,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": 1.0,
            }
        )

    prices = pd.concat([frame("STEADY", steady), frame("JUMP", jump)], ignore_index=True)
    cal = [d.date() for d in days]
    return MomentumUniverse(
        "two", prices, cal, ("JUMP", "STEADY"), date(2009, 1, 1), date(2010, 1, 1), cal[-1]
    )


def test_skip_month_ignores_the_most_recent_month():
    u = two_stock_universe()
    with_skip = make_strategy(u, skip_months=1, top_n=1)
    run(u, with_skip)
    (signal,) = with_skip.signals
    assert signal.date == date(2010, 1, 29)
    scores = with_skip.scores[signal.date]
    assert scores["JUMP"] == pytest.approx(0.0)  # its whole move is in the skipped month
    assert scores["STEADY"] == pytest.approx(np.exp(0.30) - 1)
    assert dict(signal.weights) == {"STEADY": 1.0}


def test_without_skip_the_recent_jump_wins():
    # Control: proves the previous test's result comes from the skip, not the data.
    u = two_stock_universe()
    no_skip = make_strategy(u, skip_months=0, top_n=1)
    run(u, no_skip)
    (signal,) = no_skip.signals
    assert no_skip.scores[signal.date]["JUMP"] == pytest.approx(0.5)
    assert dict(signal.weights) == {"JUMP": 1.0}


# ----- 5. eligibility edge cases -------------------------------------------------------


def test_fewer_eligible_than_top_n_spreads_over_those_available():
    u = synthetic_universes()["tidy"]
    strategy = make_strategy(u, top_n=50)
    run(u, strategy)
    for signal in strategy.signals:
        assert len(signal.weights) == len(u.symbols)
        assert sum(signal.weights.values()) == pytest.approx(1.0)


def test_no_eligible_stock_means_all_cash():
    u = two_stock_universe()
    # Lists only in December 2009: never 12 months of history.
    prices = u.prices[u.prices["date"] >= "2009-12-01"]
    first_signal_universe = MomentumUniverse(
        "young", prices, u.calendar, u.symbols, u.warmup, u.start, u.end
    )
    strategy = make_strategy(first_signal_universe)
    bt = run(first_signal_universe, strategy)
    (signal,) = strategy.signals
    assert dict(signal.weights) == {}
    assert bt.portfolio.fills == []


def test_max_missing_days_is_inclusive():
    """HOLEY's hole is 15 trading days: eligible at 15 allowed, not at 14."""
    u = synthetic_universes()["messy"]
    jul = date(2010, 7, 30)
    assert "HOLEY" in reference_scores(u, 12, 1, 15)[jul]
    assert "HOLEY" not in reference_scores(u, 12, 1, 14)[jul]
    for allowed, expect in [(15, True), (14, False)]:
        strategy = make_strategy(u, max_missing_days=allowed)
        run(u, strategy)
        assert ("HOLEY" in strategy.scores[jul]) is expect


def test_rejects_bad_settings():
    cal = synthetic_universes()["tidy"].calendar
    for bad in [
        {"lookback_months": 1, "skip_months": 1},
        {"skip_months": -1},
        {"top_n": 0},
        {"max_missing_days": -1},
    ]:
        with pytest.raises(ValueError):
            CrossSectionalMomentum(("A",), cal, **bad)
    with pytest.raises(ValueError):
        CrossSectionalMomentum((), cal)


# ----- 6. timing -----------------------------------------------------------------------


@pytest.mark.parametrize("realism", list(SETTINGS))
def test_signals_only_on_month_ends_and_fill_next_open(universe, realism):
    strategy = make_strategy(universe)
    bt = run(universe, strategy, realism=realism)
    month_ends = set(month_end_dates(universe.calendar))
    assert strategy.signals, "the strategy never traded"
    assert all(s.date in month_ends for s in strategy.signals)
    assert all(len(s.weights) <= 10 for s in strategy.signals)
    assert [r.date for r in bt.portfolio.rebalances] == [s.date for s in strategy.signals]

    # Each fill is on the trading day right after the latest signal, unless that stock had
    # no bar that day (the order waits) or its data had ended (the forced exit).
    cal = sorted(universe.calendar)
    next_day = {d: cal[i + 1] for i, d in enumerate(cal[:-1])}
    signal_days = [s.date for s in strategy.signals]
    has_bar = set(zip(universe.prices["symbol"], universe.prices["date"].dt.date, strict=True))
    last_bar = universe.prices.groupby("symbol")["date"].max().dt.date
    on_time = 0
    for fill in bt.portfolio.fills:
        latest = max(d for d in signal_days if d < fill.date)
        expected = next_day[latest]
        if fill.date == expected:
            on_time += 1
        else:
            assert fill.date > expected
            assert (fill.symbol, expected) not in has_bar or last_bar[fill.symbol] < fill.date
    assert on_time > 0.9 * len(bt.portfolio.fills)


# ----- 7. look-ahead -------------------------------------------------------------------


def perturb_all_after(prices: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """Copy of ``prices`` with every stock's OHLC after ``cutoff`` scaled randomly."""
    out = prices.copy()
    later = out["date"] > pd.Timestamp(cutoff)
    factor = np.random.default_rng(1).uniform(0.5, 1.5, int(later.sum()))
    for col in ["open", "high", "low", "close"]:
        out.loc[later, col] = out.loc[later, col].to_numpy() * factor
    return out


@pytest.mark.parametrize("realism", list(SETTINGS))
def test_past_is_unchanged_when_every_stocks_future_changes(universe, realism):
    month_ends = [
        d for d in month_end_dates(universe.calendar) if universe.start <= d <= universe.end
    ]
    # Cut exactly on a month-end (the signal day itself) and in the middle of a month.
    cutoffs = [month_ends[len(month_ends) // 3], month_ends[2 * len(month_ends) // 3]]
    cutoffs[1] = date.fromordinal(cutoffs[1].toordinal() + 10)
    for cutoff in cutoffs:
        a_strat, b_strat = make_strategy(universe), make_strategy(universe)
        a = run(universe, a_strat, realism=realism)
        b = run(universe, b_strat, perturb_all_after(universe.prices, cutoff), realism=realism)

        def before(items, cutoff=cutoff):
            return [x for x in items if x.date <= cutoff]

        assert {d: s for d, s in a_strat.scores.items() if d <= cutoff} == {
            d: s for d, s in b_strat.scores.items() if d <= cutoff
        }
        assert before(a_strat.signals) == before(b_strat.signals)
        assert before(a.execution.orders) == before(b.execution.orders)
        assert before(a.portfolio.fills) == before(b.portfolio.fills)
        # Sanity: the future really changed, so the check was not vacuous.
        later = [d for d in a_strat.scores if d > cutoff]
        assert any(a_strat.scores[d] != b_strat.scores[d] for d in later)


# ----- 8. config -----------------------------------------------------------------------


def test_config_builds_the_spec_strategy():
    cfg = load_config("config/backtest.yaml")
    m = cfg["momentum"]
    assert (m["lookback_months"], m["skip_months"], m["top_n"]) == (12, 1, 10)
    assert (
        m["max_missing_days"] == load_config(cfg["data_config"])["eligibility"]["max_missing_days"]
    ), "strategy and Phase 1 eligibility plot should use the same rule"
    assert date.fromisoformat(str(cfg["warmup_start"])) < date.fromisoformat(str(cfg["start"]))
    u = synthetic_universes()["tidy"]
    s = CrossSectionalMomentum.from_config(m, u.symbols, u.calendar)
    assert (s.lookback_months, s.skip_months, s.top_n, s.max_missing_days) == (12, 1, 10, 5)


# ----- 9. warm-up in the DataHandler, and the run script --------------------------------


def test_stock_whose_data_ended_during_warmup_is_ended_from_day_one():
    u = synthetic_universes()["tidy"]
    prices = u.prices[(u.prices["symbol"] != "S00") | (u.prices["date"] <= "2009-06-30")]
    data = HistoricDataHandler.from_frame(prices, u.calendar, u.symbols, u.start, u.end, u.warmup)
    data.update_bars()
    assert data.has_ended("S00")
    assert not data.is_active("S00")
    assert data.get_latest_bar("S00").date == date(2009, 6, 30)


def test_nothing_before_warmup_or_after_end_is_loaded():
    u = synthetic_universes()["tidy"]
    data = HistoricDataHandler.from_frame(
        u.prices, u.calendar, u.symbols, u.start, date(2010, 6, 30), date(2009, 3, 2)
    )
    days = []
    while (event := data.update_bars()) is not None:
        days.append(event.date)
    bars = data.get_latest_bars("S00", 10_000)
    assert bars[0].date == date(2009, 3, 2)
    assert bars[-1].date == days[-1] == date(2010, 6, 30)


def write_script_configs(tmp_path, end: str):
    import yaml

    u = synthetic_universes()["messy"]
    # One stock that only lists after the backtest ends, like today's newest Nifty 100 names.
    future = random_walk_prices("FUTURE", pd.bdate_range("2012-01-02", "2012-03-30"), seed=9)
    prices = pd.concat([u.prices, future], ignore_index=True)
    prices.to_parquet(tmp_path / "prices.parquet", index=False)
    cal = pd.DatetimeIndex(sorted(set(pd.to_datetime(u.calendar)) | set(future["date"])))
    pd.DataFrame({"date": cal}).to_parquet(tmp_path / "calendar.parquet", index=False)
    index = random_walk_prices("^CNX100", pd.DatetimeIndex(sorted(set(u.prices["date"]))), seed=8)
    index.to_parquet(tmp_path / "index.parquet", index=False)

    data_cfg = load_config("config/data.yaml")
    data_cfg["paths"]["clean_prices"] = str(tmp_path / "prices.parquet")
    data_cfg["paths"]["calendar"] = str(tmp_path / "calendar.parquet")
    data_cfg["paths"]["clean_index"] = str(tmp_path / "index.parquet")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg))

    bt_cfg = load_config("config/backtest.yaml")
    bt_cfg.update(
        data_config=str(tmp_path / "data.yaml"),
        warmup_start="2009-01-01",
        start="2010-01-01",
        end=end,
        in_sample_end="2011-12-30",
        reporting={**bt_cfg["reporting"], "runs_dir": str(tmp_path / "runs")},
    )
    path = tmp_path / "backtest.yaml"
    path.write_text(yaml.safe_dump(bt_cfg))
    return path


def run_momentum_script(cfg_path):
    import subprocess
    import sys

    from backtester.config import REPO_ROOT

    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_momentum.py"), "--config", str(cfg_path)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


def test_run_script_end_to_end(tmp_path):
    result = run_momentum_script(write_script_configs(tmp_path, end="2011-12-30"))
    assert result.returncode == 0, result.stderr
    assert "Total return" in result.stdout
    assert "16 stocks" in result.stdout  # FUTURE (lists after the end) is left out
    (run_dir,) = (tmp_path / "runs").iterdir()  # one complete run folder (Phase 7)
    table = pd.read_csv(run_dir / "rebalances.csv", index_col="date", parse_dates=True)
    assert len(table) == 23  # Jan 2010 to Nov 2011; Dec 2011 is the calendar's last month
    assert table["picks"].str.split(", ").map(len).eq(10).all()


def test_run_script_refuses_out_of_sample_dates(tmp_path):
    result = run_momentum_script(write_script_configs(tmp_path, end="2012-03-30"))
    assert result.returncode == 1
    assert "Refusing" in result.stderr
    assert not (tmp_path / "runs").exists()
