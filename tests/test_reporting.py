"""Phase 7 saved runs: every file is written, readable without the engine, and never overwritten."""

import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import yaml

from backtester.events import FillEvent, Side
from backtester.metrics import compute_metrics
from backtester.reporting import file_sha256, make_run_id, save_run, trades_frame

EXPECTED_FILES = {
    "manifest.json",
    "config.yaml",
    "metrics.json",
    "metrics.csv",
    "equity.csv",
    "drawdown.csv",
    "monthly_returns.csv",
    "rebalances.csv",
    "trades.csv",
    "equity.png",
    "drawdown.png",
    "monthly_returns.png",
}


@pytest.fixture
def run_inputs():
    days = pd.bdate_range("2010-01-01", "2011-06-30")
    rng = np.random.default_rng(3)
    equity = pd.DataFrame(
        {
            name: 1e6 * np.cumprod(1 + rng.normal(0.0004, 0.01, len(days)))
            for name in ("strategy", "equal_weight", "nifty100")
        },
        index=days,
    )
    equity.iloc[0] = 1e6
    rebalances = pd.DataFrame(
        {"turnover": [0.5, 0.3], "commission": [500.0, 300.0], "slippage": [100.0, 60.0]},
        index=pd.to_datetime(["2010-01-29", "2010-02-26"]).rename("date"),
    )
    fills = [FillEvent(days[20].date(), "AAA", Side.BUY, 10, 100.0, 5.0, 1.0)]
    metrics = {
        "strategy": compute_metrics(equity["strategy"], rebalances, 1e6),
        "equal_weight": compute_metrics(equity["equal_weight"], rebalances, 1e6),
        "nifty100": compute_metrics(equity["nifty100"]),
    }
    labels = {"strategy": "Strategy", "equal_weight": "Equal weight", "nifty100": "Nifty 100"}
    return dict(
        config={"initial_capital": 1000000, "momentum": {"top_n": 10}},
        equity=equity,
        labels=labels,
        metrics=metrics,
        rebalances=rebalances,
        trades=trades_frame(fills),
        manifest={"notes": ["synthetic"]},
        title="Test run",
    )


def test_run_folder_has_every_file_and_reads_back(tmp_path, run_inputs):
    run_dir = save_run(tmp_path, "run1", **run_inputs)
    assert {p.name for p in run_dir.iterdir()} == EXPECTED_FILES
    assert all((run_dir / f).stat().st_size > 0 for f in EXPECTED_FILES)

    # Everything a dashboard needs comes back with plain pandas / json / yaml.
    equity = pd.read_csv(run_dir / "equity.csv", index_col="date", parse_dates=True)
    pd.testing.assert_frame_equal(
        equity, run_inputs["equity"].rename_axis("date"), check_freq=False, atol=1e-3
    )
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert set(metrics) == {"strategy", "equal_weight", "nifty100"}
    assert metrics["strategy"]["cagr"] == pytest.approx(run_inputs["metrics"]["strategy"].cagr)
    assert metrics["nifty100"]["total_costs"] is None
    table = pd.read_csv(run_dir / "metrics.csv", index_col="metric")
    assert list(table.columns) == ["strategy", "equal_weight", "nifty100"]
    assert yaml.safe_load((run_dir / "config.yaml").read_text()) == run_inputs["config"]

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["run_id"] == "run1"
    assert manifest["notes"] == ["synthetic"]
    assert set(manifest["git"]) == {"commit", "uncommitted_changes"}
    assert manifest["series"]["strategy"] == "Strategy"

    monthly = pd.read_csv(run_dir / "monthly_returns.csv", parse_dates=["month"])
    assert set(monthly["series"]) == {"strategy", "equal_weight", "nifty100"}
    assert len(monthly) == 3 * 18  # Jan 2010 to Jun 2011
    trades = pd.read_csv(run_dir / "trades.csv")
    assert trades.loc[0, "side"] == "BUY" and trades.loc[0, "gross_value"] == 1000.0
    drawdown = pd.read_csv(run_dir / "drawdown.csv", index_col="date")
    assert (drawdown <= 0).all().all()


def test_existing_run_is_never_overwritten(tmp_path, run_inputs):
    save_run(tmp_path, "run1", **run_inputs)
    with pytest.raises(FileExistsError):
        save_run(tmp_path, "run1", **run_inputs)


def test_run_ids_sort_by_time():
    a = make_run_id("momentum", datetime(2026, 12, 8, 9, 5, 0))
    b = make_run_id("momentum", datetime(2026, 12, 8, 18, 30, 0))
    assert a == "2026-12-08_090500_momentum" and a < b


def test_file_hash_changes_with_the_data(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    h1 = file_sha256(p)
    p.write_bytes(b"abd")
    assert h1 != file_sha256(p) and len(h1) == 64
