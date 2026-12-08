"""End-to-end run of clean_data.py and plot_eligibility.py on synthetic raw data (no network)."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from backtester.config import REPO_ROOT, load_config
from backtester.prep.store import load_prices, save_prices
from tests.conftest import make_bars


def test_clean_and_plot_scripts_end_to_end(tmp_path: Path):
    days = pd.bdate_range("2008-01-01", "2012-12-31")
    stocks = pd.concat([make_bars(s, days) for s in ["AAA", "BBB", "CCC"]], ignore_index=True)
    stocks.loc[5, "close"] = 0.0  # one invalid row the cleaner must drop
    index = make_bars("^CNX100", days, 5000.0)

    cfg = load_config("config/data.yaml")
    cfg["paths"] = {k: str(tmp_path / Path(v).name) for k, v in cfg["paths"].items()}
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    save_prices(stocks, Path(cfg["paths"]["raw_prices"]))
    save_prices(index, Path(cfg["paths"]["raw_index"]))

    for script in ["clean_data.py", "plot_eligibility.py"]:
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / script), "--config", str(cfg_path)],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        assert result.returncode == 0, result.stderr

    clean = load_prices(Path(cfg["paths"]["clean_prices"]))
    assert len(clean) == len(stocks) - 1
    report = pd.read_csv(cfg["paths"]["quality_report"])
    # The dropped row is also reported as a missing day for that stock: both are expected.
    assert sorted(report["check"]) == ["invalid_price", "missing_day"]
    assert Path(cfg["paths"]["eligibility_plot"]).stat().st_size > 0
    counts = pd.read_csv(cfg["paths"]["eligibility_csv"], parse_dates=["date"])
    assert counts["date"].max() <= pd.Timestamp(cfg["eligibility"]["plot_end"])
