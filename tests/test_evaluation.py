"""Phase 8 tooling on synthetic data: grid, cost sensitivity, freeze, one-time OOS run, 2020.

The synthetic world mirrors the real timeline, shrunk: warm-up 2009, in-sample 2010-2011,
out-of-sample 2012 to mid-2013 (playing the role of 2019-2026), and an injected crash and
rebound in the index in early 2012 (playing 2020). No real prices, no network.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from backtester import freeze
from backtester.config import REPO_ROOT, load_config
from backtester.costs import CostModel
from backtester.crash_check import find_crash, monthly_in_year, window_returns
from backtester.events import Side
from backtester.experiment import (
    OutOfSampleError,
    Period,
    load_market_data,
    run_momentum_experiment,
    scale_costs,
)
from backtester.runstore import list_runs, read_run_info
from tests.engine_testkit import random_walk_prices

IN_SAMPLE_END = "2011-12-30"


# ----- the synthetic world ----------------------------------------------------------------------


def crash_factor(days: pd.DatetimeIndex) -> np.ndarray:
    """1.0, then a 35% fall from 14 Feb to 20 Mar 2012, back to 1.0 by 20 Jun 2012."""
    t = days.to_numpy()
    f = np.ones(len(days))
    a, b, c = (np.datetime64(x) for x in ("2012-02-14", "2012-03-20", "2012-06-20"))
    fall = (t > a) & (t <= b)
    f[fall] = 1 - 0.35 * (t[fall] - a) / (b - a)
    rise = (t > b) & (t < c)
    f[rise] = 0.65 + 0.35 * (t[rise] - b) / (c - b)
    return f


@pytest.fixture
def world(tmp_path: Path) -> Path:
    """Write prices, calendar, index and both configs into tmp_path; return the config path."""
    days = pd.bdate_range("2009-01-01", "2013-06-28", name="date")
    prices = pd.concat(
        [random_walk_prices(f"S{i:02d}", days, seed=500 + i) for i in range(16)],
        ignore_index=True,
    )
    prices.to_parquet(tmp_path / "prices.parquet", index=False)
    pd.DataFrame({"date": days}).to_parquet(tmp_path / "calendar.parquet", index=False)
    index = random_walk_prices("^CNX100", days, seed=7)
    index["close"] = index["close"] * crash_factor(days)
    index.to_parquet(tmp_path / "index.parquet", index=False)

    data_cfg = load_config("config/data.yaml")
    for key, fname in (
        ("clean_prices", "prices.parquet"),
        ("calendar", "calendar.parquet"),
        ("clean_index", "index.parquet"),
    ):
        data_cfg["paths"][key] = str(tmp_path / fname)
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg))

    cfg = load_config("config/backtest.yaml")
    cfg.update(
        data_config=str(tmp_path / "data.yaml"),
        warmup_start="2009-01-01",
        start="2010-01-01",
        end=IN_SAMPLE_END,
        in_sample_end=IN_SAMPLE_END,
        robustness_grid={"lookback_months": [6, 12], "top_n": [5, 10]},
        out_of_sample={"warmup_start": "2011-01-03", "start": "2012-01-02", "end": "2013-06-28"},
        reporting={**cfg["reporting"], "runs_dir": str(tmp_path / "runs")},
        evaluation={
            "reports_dir": str(tmp_path / "reports"),
            "freeze_file": str(tmp_path / "evaluation" / "frozen_rules.json"),
            "oos_log": str(tmp_path / "evaluation" / "oos_log.json"),
        },
        analysis_2020={
            "year": 2012,
            "crash_search_start": "2012-01-01",
            "crash_search_end": "2012-06-30",
            "rebound_months": [3],
        },
    )
    path = tmp_path / "backtest.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def script(name: str, cfg_path: Path, *args: str, stdin: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / name), "--config", str(cfg_path), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        input=stdin,
    )


def edit_config(cfg_path: Path, **changes) -> None:
    cfg = yaml.safe_load(cfg_path.read_text())
    for k, v in changes.items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) else v
    cfg_path.write_text(yaml.safe_dump(cfg))


def run_dirs(cfg_path: Path) -> list[Path]:
    d = cfg_path.parent / "runs"
    return sorted(d.iterdir()) if d.exists() else []


def oos_log(cfg_path: Path) -> list[dict]:
    p = cfg_path.parent / "evaluation" / "oos_log.json"
    return json.loads(p.read_text()) if p.exists() else []


# ----- costs doubled ----------------------------------------------------------------------------


def test_doubled_costs_charge_exactly_twice_the_fees():
    execution = load_config("config/backtest.yaml")["execution"]
    doubled = scale_costs(execution, 2.0)
    assert doubled["costs"]["gst_rate"] == execution["costs"]["gst_rate"]  # rate, not amount
    assert doubled["slippage_bps"] == 2 * execution["slippage_bps"]
    base, x2 = CostModel.from_config(execution["costs"]), CostModel.from_config(doubled["costs"])
    for side in (Side.BUY, Side.SELL):
        for value in (500.0, 19_999.0, 25_000.0, 1_000_000.0):  # below and above the cap
            assert x2.cost(side, value) == pytest.approx(2 * base.cost(side, value))
    assert scale_costs(execution, 2.0, scale_slippage=False)["slippage_bps"] == 10
    assert execution["costs"]["stt_rate"] == 0.001  # the input is not modified
    with pytest.raises(ValueError):
        scale_costs(execution, -1)


# ----- the in-sample guard ----------------------------------------------------------------------


def test_in_sample_reads_never_include_later_prices(world: Path):
    cfg = load_config(world)
    market = load_market_data(load_config(cfg["data_config"]), Period.in_sample(cfg))
    assert market.prices["date"].max() <= pd.Timestamp(IN_SAMPLE_END)
    assert pd.to_datetime(market.index_prices["date"]).max() <= pd.Timestamp(IN_SAMPLE_END)
    assert max(market.calendar) <= date.fromisoformat(IN_SAMPLE_END)


def test_experiment_refuses_out_of_sample_without_permission(world: Path):
    cfg = load_config(world)
    data_cfg = load_config(cfg["data_config"])
    period = Period.out_of_sample(cfg)
    market = load_market_data(data_cfg, period)
    with pytest.raises(OutOfSampleError):
        run_momentum_experiment(
            cfg, data_cfg, market=market, period=period, name="x", command="test"
        )
    assert run_dirs(world) == []


@pytest.mark.parametrize(
    "name", ["run_robustness_grid.py", "run_cost_sensitivity.py", "run_momentum.py"]
)
def test_in_sample_scripts_refuse_dates_past_in_sample_end(world: Path, name: str):
    edit_config(world, end="2012-06-29")
    result = script(name, world)
    assert result.returncode == 1
    assert "Refusing" in result.stderr
    assert run_dirs(world) == []


# ----- robustness grid and cost sensitivity -----------------------------------------------------


def test_robustness_grid_end_to_end(world: Path):
    result = script("run_robustness_grid.py", world)
    assert result.returncode == 0, result.stderr
    runs = run_dirs(world)
    assert len(runs) == 4
    assert {r.name.split("_", 2)[2] for r in runs} == {
        "grid-momentum-6-1-top5",
        "grid-momentum-6-1-top10",
        "grid-momentum-12-1-top5",
        "grid-momentum-12-1-top10",
    }
    for r in runs:  # every cell is in-sample and readable by the dashboard
        assert not read_run_info(r).out_of_sample
        assert pd.read_csv(r / "equity.csv")["date"].max() <= IN_SAMPLE_END
    (summary,) = (world.parent / "reports").iterdir()
    table = pd.read_csv(summary / "grid.csv")
    assert len(table) == 4 and (summary / "grid.png").exists()
    assert "(frozen)" in (summary / "summary.md").read_text()
    assert set(json.loads((summary / "manifest.json").read_text())["runs"]) == {
        r.name for r in runs
    }
    # The cached equal-weight benchmark is the same in every cell ...
    ew = [pd.read_csv(r / "equity.csv")["equal_weight"] for r in runs]
    assert all(e.equals(ew[0]) for e in ew)
    # ... and equals an uncached run of the main script, as does the 12-1 top-10 cell.
    assert script("run_momentum.py", world).returncode == 0
    (main,) = [r for r in run_dirs(world) if r.name.endswith("_momentum-12-1-top10")]
    (cell,) = [r for r in runs if r.name.endswith("grid-momentum-12-1-top10")]
    a, b = pd.read_csv(main / "equity.csv"), pd.read_csv(cell / "equity.csv")
    pd.testing.assert_frame_equal(a, b)
    # Different settings really give different portfolios.
    assert table["cagr"].nunique() > 1


def test_cost_sensitivity_end_to_end(world: Path):
    result = script("run_cost_sensitivity.py", world)
    assert result.returncode == 0, result.stderr
    runs = run_dirs(world)
    assert len(runs) == 2
    (summary,) = (world.parent / "reports").iterdir()
    table = pd.read_csv(summary / "costs.csv").set_index("cost_multiplier")
    assert table.loc[2.0, "total_costs"] > table.loc[1.0, "total_costs"]
    assert table.loc[2.0, "cagr"] < table.loc[1.0, "cagr"]
    assert table.loc[1.0, "cagr_change_vs_1x"] == 0
    x2 = next(r for r in runs if "costs-x2" in r.name)
    used = yaml.safe_load((x2 / "config.yaml").read_text())["backtest"]["execution"]
    assert used["slippage_bps"] == 20  # the saved config is the one actually used


# ----- freeze and the one-time out-of-sample run ------------------------------------------------


def test_oos_refuses_without_a_freeze(world: Path):
    result = script("run_out_of_sample.py", world, "--yes")
    assert result.returncode == 1 and "No freeze record" in result.stderr
    assert run_dirs(world) == [] and oos_log(world) == []


def test_freeze_needs_typed_confirmation(world: Path):
    result = script("freeze_rules.py", world, stdin="yes\n")
    assert result.returncode == 1 and "Cancelled" in result.stdout
    assert not (world.parent / "evaluation" / "frozen_rules.json").exists()


def test_oos_runs_once_then_refuses(world: Path):
    assert script("freeze_rules.py", world, "--yes", "--note", "test").returncode == 0
    record = json.loads((world.parent / "evaluation" / "frozen_rules.json").read_text())
    assert record["note"] == "test" and len(record["rules_sha256"]) == 64

    first = script("run_out_of_sample.py", world, "--yes")
    assert first.returncode == 0, first.stderr
    (run,) = run_dirs(world)
    assert run.name.endswith("_oos-momentum-12-1-top10")
    eq = pd.read_csv(run / "equity.csv", parse_dates=["date"])
    assert eq["date"].min() == pd.Timestamp("2012-01-02")
    assert eq["date"].max() == pd.Timestamp("2013-06-28")
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["out_of_sample"] is True
    assert manifest["freeze"]["rules_sha256"] == record["rules_sha256"]
    assert read_run_info(run).out_of_sample  # hidden by default in the dashboard
    log = oos_log(world)
    assert [e["status"] for e in log] == ["completed"] and log[0]["run_id"] == run.name

    # A second run is refused, and a forced one needs a reason.
    again = script("run_out_of_sample.py", world, "--yes")
    assert again.returncode == 1 and "already been attempted" in again.stderr
    no_reason = script("run_out_of_sample.py", world, "--yes", "--force-rerun")
    assert no_reason.returncode == 1 and "--reason" in no_reason.stderr
    assert len(run_dirs(world)) == 1 and len(oos_log(world)) == 1

    forced = script("run_out_of_sample.py", world, "--yes", "--force-rerun", "--reason", "demo")
    assert forced.returncode == 0, forced.stderr
    log = oos_log(world)
    assert len(log) == 2 and log[1]["forced"] and log[1]["reason"] == "demo"

    # Freezing again after the out-of-sample run is refused outright.
    refreeze = script("freeze_rules.py", world, "--yes", "--refreeze", "--reason", "x")
    assert refreeze.returncode == 1 and "already been attempted" in refreeze.stderr


def test_oos_refuses_if_rules_change_after_freeze(world: Path):
    assert script("freeze_rules.py", world, "--yes").returncode == 0
    edit_config(world, momentum={"top_n": 5})
    result = script("run_out_of_sample.py", world, "--yes")
    assert result.returncode == 1
    assert "rules changed" in result.stderr and "momentum" in result.stderr
    assert run_dirs(world) == [] and oos_log(world) == []


def test_oos_refuses_if_data_changes_after_freeze(world: Path):
    assert script("freeze_rules.py", world, "--yes").returncode == 0
    prices = pd.read_parquet(world.parent / "prices.parquet")
    prices.loc[0, "close"] *= 1.01
    prices.to_parquet(world.parent / "prices.parquet", index=False)
    result = script("run_out_of_sample.py", world, "--yes")
    assert result.returncode == 1 and "clean_prices" in result.stderr
    assert oos_log(world) == []


def test_path_settings_are_not_part_of_the_rules(world: Path):
    cfg = load_config(world)
    moved = {**cfg, "reporting": {**cfg["reporting"], "runs_dir": "elsewhere"}}
    assert freeze.fingerprint(freeze.frozen_rules(cfg)) == freeze.fingerprint(
        freeze.frozen_rules(moved)
    )
    changed = {**cfg, "execution": {**cfg["execution"], "slippage_bps": 11}}
    assert freeze.fingerprint(freeze.frozen_rules(cfg)) != freeze.fingerprint(
        freeze.frozen_rules(changed)
    )


def test_refreeze_needs_a_reason_and_keeps_the_old_record(world: Path):
    assert script("freeze_rules.py", world, "--yes").returncode == 0
    twice = script("freeze_rules.py", world, "--yes")
    assert twice.returncode == 1 and "already frozen" in twice.stderr
    edit_config(world, momentum={"top_n": 5})
    re = script("freeze_rules.py", world, "--yes", "--refreeze", "--reason", "fixed a bug")
    assert re.returncode == 0, re.stderr
    record = json.loads((world.parent / "evaluation" / "frozen_rules.json").read_text())
    assert record["refreeze_reason"] == "fixed a bug"
    assert record["superseded"][0]["rules"]["momentum"]["top_n"] == 10
    assert record["rules"]["momentum"]["top_n"] == 5


def test_verify_freeze_notices_code_changes(world: Path, monkeypatch):
    cfg = load_config(world)
    data_cfg = load_config(cfg["data_config"])
    record = freeze.make_freeze_record(cfg, data_cfg)
    assert freeze.verify_freeze(record, cfg, data_cfg) == []
    monkeypatch.setattr(freeze, "code_fingerprint", lambda: "different")
    (problem,) = freeze.verify_freeze(record, cfg, data_cfg)
    assert "engine code" in problem


# ----- the 2020 (here: 2012) crash check --------------------------------------------------------


def test_find_crash_and_window_returns_by_hand():
    days = pd.bdate_range("2020-01-01", "2020-12-31")
    nifty = pd.Series(100.0, index=days)
    nifty.loc["2020-02-20":"2020-03-23"] = np.linspace(
        110, 60, len(nifty.loc["2020-02-20":"2020-03-23"])
    )
    nifty.loc["2020-03-24":] = 90.0
    crash = find_crash(nifty, date(2020, 1, 1), date(2020, 6, 30), [3])
    assert crash.peak == pd.Timestamp("2020-02-20")
    assert crash.trough == pd.Timestamp("2020-03-23")
    assert crash.rebound_ends[3] == pd.Timestamp("2020-06-23")
    eq = pd.DataFrame({"strategy": nifty * 2, "equal_weight": nifty, "nifty100": nifty})
    w = window_returns(eq, crash, 2020)
    assert w.iloc[0]["nifty100"] == pytest.approx(60 / 110 - 1)
    assert w.iloc[1]["strategy"] == pytest.approx(90 / 60 - 1)
    assert w.iloc[2]["equal_weight"] == pytest.approx(90 / 100 - 1)
    assert w["strategy_minus_ew"].abs().max() == pytest.approx(0)
    monthly = monthly_in_year(eq, 2020)
    assert len(monthly) == 12
    with pytest.raises(ValueError):
        find_crash(nifty, date(2020, 1, 1), date(2020, 6, 30), [12])  # past the end


def test_analyze_2020_needs_the_oos_run(world: Path):
    result = script("analyze_2020.py", world)
    assert result.returncode == 1 and "No out-of-sample run" in result.stderr


def test_analyze_2020_end_to_end(world: Path):
    assert script("freeze_rules.py", world, "--yes").returncode == 0
    assert script("run_out_of_sample.py", world, "--yes").returncode == 0
    result = script("analyze_2020.py", world)
    assert result.returncode == 0, result.stderr
    (out,) = (world.parent / "reports").iterdir()
    manifest = json.loads((out / "manifest.json").read_text())
    # The trough is the index's own low in the search window, near the injected 20 Mar low.
    index = pd.read_parquet(world.parent / "index.parquet").set_index("date")["close"]
    low = index.loc["2012-01-01":"2012-06-30"].idxmin()
    assert manifest["trough"] == f"{low:%Y-%m-%d}"
    assert "2012-03-01" <= manifest["trough"] <= "2012-04-15"
    windows = pd.read_csv(out / "windows.csv")
    assert len(windows) == 3 and windows.loc[0, "nifty100"] < -0.2
    assert (out / "2012.png").exists()
    reb = pd.read_csv(out / "rebalances.csv")
    assert reb["signal_date"].str.startswith("2012").all() and len(reb) == 12
    # Still exactly one run: the analysis never re-runs the backtest.
    runs, _ = list_runs(world.parent / "runs")
    assert len(runs) == 1


def test_real_config_phase8_sections_are_consistent():
    cfg = load_config("config/backtest.yaml")
    oos = Period.out_of_sample(cfg)
    assert oos.start > date.fromisoformat(str(cfg["in_sample_end"])) >= Period.in_sample(cfg).end
    assert cfg["robustness_grid"] == {"lookback_months": [6, 9, 12], "top_n": [5, 10, 20]}
    assert cfg["cost_sensitivity"]["multipliers"] == [1.0, 2.0]
    assert cfg["momentum"]["lookback_months"] in cfg["robustness_grid"]["lookback_months"]
    assert cfg["momentum"]["top_n"] in cfg["robustness_grid"]["top_n"]
    freeze.frozen_rules(cfg)  # every rule section is present
