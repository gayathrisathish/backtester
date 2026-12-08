"""Tests for HistoricDataHandler: day-by-day replay and no access to future bars.

(The dedicated look-ahead test that runs a full strategy is Phase 3; these check the
DataHandler's own guarantees.)
"""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from backtester.data import HistoricDataHandler
from backtester.prep.store import save_prices
from tests.conftest import TOY_DAYS, make_bars, toy_bars, toy_handler


def test_streams_one_calendar_day_at_a_time_then_stops():
    data = toy_handler()
    assert data.current_date is None
    seen = []
    while (event := data.update_bars()) is not None:
        seen.append(event.date)
        assert data.current_date == event.date
    assert seen == TOY_DAYS
    assert data.update_bars() is None


def test_nothing_visible_before_first_update():
    data = toy_handler()
    assert data.get_latest_bars("AAA", 10) == []
    assert data.get_latest_bar("AAA") is None


def test_latest_bars_never_include_future_days():
    data = toy_handler()
    for i, day in enumerate(TOY_DAYS):
        data.update_bars()
        bars = data.get_latest_bars("AAA", 100)
        assert [b.date for b in bars] == TOY_DAYS[: i + 1]  # oldest first, ends today
        assert max(b.date for b in bars) == day


def test_latest_bars_respects_n():
    data = toy_handler()
    for _ in range(4):
        data.update_bars()
    assert [b.date for b in data.get_latest_bars("AAA", 2)] == TOY_DAYS[2:4]
    assert data.get_latest_bar("AAA").date == TOY_DAYS[3]


def test_returned_list_cannot_expose_hidden_bars():
    data = toy_handler()
    data.update_bars()
    bars = data.get_latest_bars("AAA", 5)
    bars.clear()  # mutating the copy must not affect the handler
    assert len(data.get_latest_bars("AAA", 5)) == 1


def test_gap_day_keeps_previous_bar_and_is_not_filled():
    gappy = [b for b in toy_bars() if b.date != TOY_DAYS[2]]
    data = toy_handler(gappy)
    for _ in range(3):
        data.update_bars()
    assert data.current_date == TOY_DAYS[2]  # the calendar still advances
    assert not data.has_bar_today("AAA")
    assert data.get_latest_bar("AAA").date == TOY_DAYS[1]
    assert len(data.get_latest_bars("AAA", 10)) == 2


def test_bars_outside_window_or_off_calendar_are_never_loaded():
    sunday = date(2010, 1, 10)
    later = [*toy_bars(), *toy_bars(days=[sunday, date(2010, 1, 11)])]
    data = HistoricDataHandler(
        later, [*TOY_DAYS, date(2010, 1, 11)], ["AAA"], TOY_DAYS[0], TOY_DAYS[-1]
    )
    while data.update_bars() is not None:
        pass
    assert data.get_latest_bar("AAA").date == TOY_DAYS[-1]
    assert len(data.get_latest_bars("AAA", 100)) == len(TOY_DAYS)


def test_invalid_requests():
    data = toy_handler()
    data.update_bars()
    with pytest.raises(KeyError):
        data.get_latest_bars("ZZZ")
    with pytest.raises(ValueError):
        data.get_latest_bars("AAA", 0)


def test_invalid_construction():
    with pytest.raises(ValueError, match="no bars"):
        toy_handler(symbols=("AAA", "BBB"))
    with pytest.raises(ValueError, match="duplicate bars"):
        toy_handler([*toy_bars(), toy_bars()[0]])
    with pytest.raises(ValueError, match="after end"):
        HistoricDataHandler(toy_bars(), TOY_DAYS, ["AAA"], TOY_DAYS[-1], TOY_DAYS[0])


def test_from_frame_uses_long_format_and_filters_by_date():
    days = pd.bdate_range("2010-01-01", "2010-03-31")
    prices = pd.concat([make_bars("AAA", days), make_bars("BBB", days)], ignore_index=True)
    data = HistoricDataHandler.from_frame(
        prices, days, ["AAA"], date(2010, 2, 1), date(2010, 2, 26)
    )
    assert data.symbols == ("AAA",)
    first = data.update_bars()
    assert first.date == date(2010, 2, 1)
    bar = data.get_latest_bar("AAA")
    row = prices[(prices["symbol"] == "AAA") & (prices["date"] == "2010-02-01")].iloc[0]
    assert (bar.open, bar.close) == (pytest.approx(row["open"]), pytest.approx(row["close"]))


def test_from_parquet_round_trip_and_missing_files(tmp_path: Path):
    days = pd.bdate_range("2010-01-01", "2010-01-29")
    save_prices(make_bars("AAA", days), tmp_path / "prices.parquet")
    pd.DataFrame({"date": days}).to_parquet(tmp_path / "calendar.parquet", index=False)
    data = HistoricDataHandler.from_parquet(
        tmp_path / "prices.parquet",
        tmp_path / "calendar.parquet",
        ["AAA"],
        date(2010, 1, 1),
        date(2010, 1, 29),
    )
    n = 0
    while data.update_bars() is not None:
        n += 1
    assert n == len(days)

    with pytest.raises(FileNotFoundError):
        HistoricDataHandler.from_parquet(
            tmp_path / "nope.parquet",
            tmp_path / "calendar.parquet",
            ["AAA"],
            date(2010, 1, 1),
            date(2010, 1, 29),
        )
