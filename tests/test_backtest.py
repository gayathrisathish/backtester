"""Tests for the main loop, and an end-to-end run of the demo script on synthetic data.

The rigorous correctness checks (match a pandas calculation on real data, look-ahead,
accounting) are Phase 3. Here the toy numbers are simple enough to check by hand.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from backtester.backtest import Backtest
from backtester.config import REPO_ROOT, load_config
from backtester.execution import SimulatedExecutionHandler
from backtester.portfolio import Portfolio
from backtester.prep.store import save_prices
from backtester.strategy import BuyAndHold
from tests.conftest import TOY_DAYS, make_bars, toy_handler

# Toy prices: day i has open 100 + 10i and close 105 + 10i.
CAPITAL = 1_000_000.0


def run_toy() -> tuple[Backtest, Portfolio]:
    data = toy_handler()
    portfolio = Portfolio(data, CAPITAL)
    bt = Backtest(data, BuyAndHold("AAA"), portfolio, SimulatedExecutionHandler(data))
    bt.run()
    return bt, portfolio


def test_buy_and_hold_end_to_end_by_hand():
    bt, pf = run_toy()
    # Signal on day 0's close, filled at day 1's open (110), all cash spent.
    (fill,) = pf.fills
    assert (fill.date, fill.fill_price) == (TOY_DAYS[1], 110.0)
    shares = CAPITAL / 110.0
    assert fill.quantity == pytest.approx(shares)
    assert pf.cash == pytest.approx(0.0, abs=1e-6)
    assert bt.execution.pending_orders == []

    # One equity point per trading day; day 0 is all cash, later days are shares x close.
    curve = pf.equity_curve
    assert [p.date for p in curve] == TOY_DAYS
    assert curve[0].total == CAPITAL
    for i in range(1, 5):
        assert curve[i].total == pytest.approx(shares * (105.0 + 10 * i))


def test_day_of_fill_is_marked_at_that_day_close_not_open():
    _, pf = run_toy()
    # Bought at 110 on day 1; the day-1 equity point uses day-1's close of 115.
    assert pf.equity_curve[1].total == pytest.approx(CAPITAL * 115.0 / 110.0)


def write_configs(tmp_path: Path, end: str) -> Path:
    days = pd.bdate_range("2010-01-01", "2010-06-30")
    save_prices(make_bars("AAA", days), tmp_path / "prices.parquet")
    pd.DataFrame({"date": days}).to_parquet(tmp_path / "calendar.parquet", index=False)

    data_cfg = load_config("config/data.yaml")
    data_cfg["paths"]["clean_prices"] = str(tmp_path / "prices.parquet")
    data_cfg["paths"]["calendar"] = str(tmp_path / "calendar.parquet")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg))

    bt_cfg = load_config("config/backtest.yaml")
    bt_cfg.update(
        data_config=str(tmp_path / "data.yaml"),
        start="2010-01-01",
        end=end,
        in_sample_end="2010-06-30",
        buy_and_hold={"symbol": "AAA"},
        output={"plot": str(tmp_path / "bh_{symbol}.png")},
    )
    path = tmp_path / "backtest.yaml"
    path.write_text(yaml.safe_dump(bt_cfg))
    return path


def run_script(cfg_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_buy_and_hold.py"),
            "--config",
            str(cfg_path),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


def test_demo_script_runs_and_plots(tmp_path: Path):
    result = run_script(write_configs(tmp_path, end="2010-06-30"))
    assert result.returncode == 0, result.stderr
    assert "Total return" in result.stdout
    assert "Fees paid" in result.stdout
    assert (tmp_path / "bh_AAA.png").stat().st_size > 0


def test_demo_script_refuses_out_of_sample_dates(tmp_path: Path):
    result = run_script(write_configs(tmp_path, end="2010-07-31"))
    assert result.returncode == 1
    assert "Refusing" in result.stderr
    assert not (tmp_path / "bh_AAA.png").exists()
