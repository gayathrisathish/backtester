"""Reading saved runs back (runstore.py) and the dashboard page that shows them.

Runs are built with the real save_run (Phase 7) from synthetic numbers, so these tests also
check that the dashboard keeps up with the run format.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtester.metrics import compute_metrics
from backtester.reporting import save_run
from backtester.runstore import (
    calendar_year_returns,
    config_differences,
    costs_by_year,
    headline_runs,
    holdings_by_rebalance,
    latest_reports,
    list_runs,
    load_run,
    membership_matrix,
    monthly_grid,
    positions_after_fills,
    split_picks,
)

REPO = Path(__file__).resolve().parents[1]


def make_run(
    runs_dir: Path,
    run_id: str,
    end: str = "2011-06-30",
    top_n: int = 2,
    frictionless: bool = False,
    evaluation: dict | None = None,
) -> Path:
    days = pd.bdate_range("2010-01-01", end)
    rng = np.random.default_rng(len(run_id))
    equity = pd.DataFrame(
        {
            s: 1e6 * np.cumprod(1 + rng.normal(0.0004, 0.01, len(days)))
            for s in ("strategy", "equal_weight", "nifty100")
        },
        index=days,
    )
    equity.iloc[0] = 1e6
    signal = pd.to_datetime(["2010-01-29", "2010-02-26", "2010-03-31"]).rename("date")
    rebalances = pd.DataFrame(
        {
            "turnover": [0.5, 0.3, 0.2],
            "commission": [500.0, 300.0, 200.0],
            "slippage": [100.0, 60.0, 40.0],
            "eligible": [40, 41, 42],
            "picks": ["AAA, BBB", "BBB, CCC", "BBB, CCC"],
        },
        index=signal,
    )
    trades = pd.DataFrame(
        {
            "date": pd.to_datetime(["2010-02-01", "2010-02-01", "2010-03-01", "2010-03-01"]),
            "symbol": ["AAA", "BBB", "AAA", "CCC"],
            "side": ["BUY", "BUY", "SELL", "BUY"],
            "quantity": [10, 20, 10, 5],
            "fill_price": [100.0, 50.0, 110.0, 200.0],
            "gross_value": [1000.0, 1000.0, 1100.0, 1000.0],
            "fees": [1.0, 1.0, 1.0, 1.0],
            "slippage": [0.1, 0.1, 0.1, 0.1],
        }
    )
    metrics = {
        "strategy": compute_metrics(equity["strategy"], rebalances, 1e6),
        "equal_weight": compute_metrics(equity["equal_weight"], rebalances, 1e6),
        "nifty100": compute_metrics(equity["nifty100"]),
    }
    labels = {"strategy": "Momentum test", "equal_weight": "EW", "nifty100": "Nifty 100"}
    cfg = {
        "initial_capital": 1000000,
        "start": "2010-01-01",
        "end": end,
        "in_sample_end": "2018-12-31",
        "momentum": {"top_n": top_n},
        "reporting": {"runs_dir": "runs"},
    }
    return save_run(
        runs_dir,
        run_id,
        config={"backtest": cfg, "data": {}},
        equity=equity,
        labels=labels,
        metrics=metrics,
        rebalances=rebalances,
        trades=trades,
        title="Test",
        manifest={
            "frictionless": frictionless,
            "period": {"start": "2010-01-01", "end": f"{days[-1]:%Y-%m-%d}"},
            "notes": ["synthetic"],
            **({"evaluation": evaluation} if evaluation else {}),
        },
    )


@pytest.fixture
def runs_dir(tmp_path):
    make_run(tmp_path, "2026-12-01_100000_momentum-a")
    make_run(tmp_path, "2026-12-02_100000_momentum-b", top_n=3, frictionless=True)
    return tmp_path


def test_runs_are_listed_newest_first_and_broken_folders_reported(runs_dir):
    (runs_dir / "half-written").mkdir()  # e.g. a run that crashed before its manifest
    (runs_dir / "notes.txt").write_text("not a run")
    runs, skipped = list_runs(runs_dir)
    assert [r.run_id for r in runs] == [
        "2026-12-02_100000_momentum-b",
        "2026-12-01_100000_momentum-a",
    ]
    assert runs[0].name == "momentum-b" and runs[0].frictionless
    assert runs[0].strategy_label == "Momentum test"
    assert len(skipped) == 1 and skipped[0].startswith("half-written")
    assert list_runs(runs_dir / "missing") == ([], [])


def test_out_of_sample_runs_are_flagged(tmp_path):
    make_run(tmp_path, "2026-12-03_100000_in", end="2018-12-31")
    make_run(tmp_path, "2026-12-03_110000_oos", end="2019-03-29")
    flags = {r.name: r.out_of_sample for r in list_runs(tmp_path)[0]}
    assert flags == {"in": False, "oos": True}


def test_run_without_known_dates_counts_as_out_of_sample(tmp_path):
    run_dir = make_run(tmp_path, "2026-12-03_100000_x")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    del manifest["period"]
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    assert list_runs(tmp_path)[0][0].out_of_sample


def test_load_run_reads_every_table(runs_dir):
    run = load_run(runs_dir / "2026-12-01_100000_momentum-a")
    assert run.series == ["strategy", "equal_weight", "nifty100"]
    assert run.labels["strategy"] == "Momentum test"
    assert run.equity.iloc[0].tolist() == [1e6, 1e6, 1e6]
    assert isinstance(run.equity.index, pd.DatetimeIndex)
    assert (run.drawdown <= 0).all().all()
    assert run.rebalances.index[0] == pd.Timestamp("2010-01-29")
    assert run.metrics["nifty100"]["total_costs"] is None
    assert run.backtest_config["momentum"]["top_n"] == 2
    assert set(run.images) == {"equity", "drawdown", "monthly_returns"}


def test_monthly_grid_compounds_the_year():
    monthly = pd.DataFrame(
        {
            "month": pd.to_datetime(["2010-11-01", "2010-12-01", "2011-01-01"]),
            "series": "strategy",
            "return": [0.10, -0.10, 0.05],
        }
    )
    grid = monthly_grid(monthly, "strategy")
    assert grid.loc[2010, "Year"] == pytest.approx(1.1 * 0.9 - 1)
    assert grid.loc[2011, "Year"] == pytest.approx(0.05)
    assert np.isnan(grid.loc[2010, 1])  # months before the run stay blank, not zero


def test_calendar_year_returns_chain_from_the_previous_year_end():
    idx = pd.to_datetime(["2010-01-04", "2010-12-31", "2011-06-30", "2011-12-30"])
    eq = pd.DataFrame({"strategy": [100.0, 110.0, 99.0, 121.0]}, index=idx)
    yr = calendar_year_returns(eq)
    assert yr.loc[2010, "strategy"] == pytest.approx(0.10)
    assert yr.loc[2011, "strategy"] == pytest.approx(121 / 110 - 1)
    # Same answer as compounding: (1 + r2010) * (1 + r2011) = end / start.
    assert (1 + yr["strategy"]).prod() == pytest.approx(121 / 100)


def test_positions_are_rebuilt_from_the_trade_log(runs_dir):
    run = load_run(runs_dir / "2026-12-01_100000_momentum-a")
    pos = positions_after_fills(run.trades)
    assert pos.loc["2010-02-01"].to_dict() == {"AAA": 10, "BBB": 20, "CCC": 0}
    assert pos.loc["2010-03-01"].to_dict() == {"AAA": 0, "BBB": 20, "CCC": 5}
    assert positions_after_fills(run.trades.iloc[0:0]).empty


def test_holdings_by_rebalance_links_signals_to_fills(runs_dir):
    run = load_run(runs_dir / "2026-12-01_100000_momentum-a")
    book = holdings_by_rebalance(run.rebalances, run.trades)
    feb = book.loc["2010-02-26"]
    assert feb["picks"] == ["BBB", "CCC"]
    assert feb["fill_date"] == pd.Timestamp("2010-03-01")  # next trade date after the signal
    assert feb["added"] == ["CCC"] and feb["removed"] == ["AAA"]
    assert pd.isna(book.loc["2010-03-31", "fill_date"])  # nothing traded afterwards
    assert book.loc["2010-03-31", "added"] == []


def test_membership_matrix_and_costs(runs_dir):
    run = load_run(runs_dir / "2026-12-01_100000_momentum-a")
    m = membership_matrix(run.rebalances)
    assert m.loc["2010-01-29", "AAA"] == 1 and m.loc["2010-02-26", "BBB"] == 1
    assert np.isnan(m.loc["2010-02-26", "AAA"])
    assert m.notna().sum().to_dict() == {"AAA": 1, "BBB": 3, "CCC": 2}
    costs = costs_by_year(run.rebalances)
    assert costs.loc[2010].to_dict() == {"fees": 1000.0, "slippage": 200.0}
    assert split_picks(np.nan) == [] and split_picks(" A ,B") == ["A", "B"]


def test_config_differences_skip_paths_and_identical_values():
    a = {"momentum": {"top_n": 10, "lookback_months": 12}, "reporting": {"runs_dir": "x"}}
    b = {
        "momentum": {"top_n": 5, "lookback_months": 12},
        "reporting": {"runs_dir": "y"},
        "extra": 1,
    }
    diff = config_differences({"a": a, "b": b})
    assert list(diff.index) == ["extra", "momentum.top_n"]
    assert diff.loc["momentum.top_n"].tolist() == ["10", "5"]


# ----- run titles, headline runs and reports ---------------------------------------------------


def test_runs_get_plain_titles_from_their_manifest(tmp_path):
    make_run(tmp_path, "2026-12-03_100000_momentum-12-1-top10", end="2018-12-31")
    make_run(
        tmp_path, "2026-12-03_110000_grid", evaluation={"kind": "robustness_grid", "cell": [6, 5]}
    )
    make_run(
        tmp_path,
        "2026-12-03_120000_costs",
        evaluation={"kind": "cost_sensitivity", "multiplier": 2.0},
    )
    make_run(
        tmp_path, "2026-12-03_130000_oos", end="2019-03-29", evaluation={"kind": "out_of_sample"}
    )
    make_run(
        tmp_path,
        "2026-12-03_140000_v2",
        end="2019-03-29",
        evaluation={"kind": "survivorship", "universe": "v2"},
    )
    titles = {r.name: r.label for r in list_runs(tmp_path)[0]}
    assert titles == {
        "momentum-12-1-top10": "Main run · 2010–2018",
        "grid": "Robustness grid · 6-1, top 5 · 2010–Jun 2011",
        "costs": "Cost sensitivity · costs ×2 · 2010–Jun 2011",
        "oos": "Out-of-sample · today's list · 2010–Mar 2019",
        "v2": "Survivorship · point-in-time list · 2010–Mar 2019",
    }


def test_headline_runs_pick_the_newest_of_each_step(tmp_path):
    make_run(tmp_path, "2026-12-01_100000_main-old", end="2018-12-31")
    make_run(tmp_path, "2026-12-02_100000_main-new", end="2018-12-31")
    make_run(tmp_path, "2026-12-03_100000_main-frictionless", end="2018-12-31", frictionless=True)
    make_run(
        tmp_path, "2026-12-03_110000_oos", end="2019-03-29", evaluation={"kind": "out_of_sample"}
    )
    make_run(
        tmp_path, "2026-12-03_120000_v2-in", evaluation={"kind": "survivorship", "universe": "v2"}
    )
    heads = headline_runs(list_runs(tmp_path)[0])
    assert heads["in_sample"].name == "main-new"  # newest, with costs
    assert heads["oos_v1"].name == "oos"
    assert "oos_v2" not in heads  # the only v2 run is in-sample


def test_latest_reports_keep_the_newest_of_each_kind(tmp_path):
    for name, kind, value in [
        ("2026-12-01_100000_robustness-grid", "robustness-grid", 1),
        ("2026-12-02_100000_robustness-grid", "robustness-grid", 2),
        ("2026-12-02_110000_2020-check", "2020-check", 3),
    ]:
        d = tmp_path / name
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"summary": kind}))
        (d / "summary.md").write_text(f"# {kind}")
        pd.DataFrame({"x": [value]}).to_csv(d / "grid.csv", index=False)
    (tmp_path / "no-manifest").mkdir()
    reps = latest_reports(tmp_path, tmp_path / "missing")
    assert set(reps) == {"robustness-grid", "2020-check"}
    assert reps["robustness-grid"].tables["grid"]["x"].tolist() == [2]
    assert reps["2020-check"].summary_md == "# 2020-check"


# ----- the Streamlit app ---------------------------------------------------------------------

APP = str(REPO / "dashboard" / "app.py")
PAGES = ["views/explorer.py", "views/robustness.py", "views/survivorship.py", "views/compare.py"]
# A phrase each page always shows, to prove the switch really opened that page.
PAGE_MARKERS = {
    "views/robustness.py": "Is the result robust?",
    "views/survivorship.py": "What today's index list hides",
    "views/compare.py": "Compare runs",
}


def _app(monkeypatch, runs_dir: Path, reports_dir: Path | None = None):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("BACKTESTER_RUNS_DIR", str(runs_dir))
    monkeypatch.setenv("BACKTESTER_REPORTS_DIR", str(reports_dir or runs_dir / "no-reports"))
    return AppTest.from_file(APP, default_timeout=60).run()


def _visit_every_page(at) -> list[str]:
    """Open each page and every tab's content; return the page titles seen."""
    assert not at.exception, at.exception
    seen = ["overview"]
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, (page, at.exception)
        if page in PAGE_MARKERS:
            assert any(PAGE_MARKERS[page] in m.value for m in at.markdown), page
        seen.append(page)
    return seen


def test_every_page_renders_with_synthetic_runs(monkeypatch, runs_dir):
    at = _app(monkeypatch, runs_dir)
    _visit_every_page(at)
    # The run explorer: five tabs, and picking the other run re-renders cleanly.
    at.switch_page("views/explorer.py").run()
    assert [t.label for t in at.tabs][:5] == [
        "Performance",
        "Returns",
        "Holdings",
        "Trading & costs",
        "Reproduce",
    ]
    at.selectbox[0].select_index(1).run()
    assert not at.exception


def test_out_of_sample_runs_are_shown_and_labelled(monkeypatch, tmp_path):
    # Phase 8 is done, so out-of-sample runs are no longer hidden; they carry a badge instead.
    make_run(
        tmp_path, "2026-12-03_110000_oos", end="2019-03-29", evaluation={"kind": "out_of_sample"}
    )
    at = _app(monkeypatch, tmp_path)
    at.switch_page("views/explorer.py").run()
    assert not at.exception
    assert any("Out-of-sample · run once" in m.value for m in at.markdown)


def test_dashboard_with_no_runs_explains_what_to_do(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path / "empty")
    assert not at.exception
    assert any("run_momentum.py" in c.value for c in at.code)
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, page


@pytest.mark.skipif(
    not (REPO / "runs").is_dir() or not (REPO / "reports" / "evaluation").is_dir(),
    reason="needs the saved runs and reports committed in the repo",
)
def test_every_page_renders_with_the_real_saved_runs(monkeypatch):
    from streamlit.testing.v1 import AppTest

    # The repo's own runs/ and the config's two report folders, exactly as a visitor sees them.
    monkeypatch.delenv("BACKTESTER_RUNS_DIR", raising=False)
    monkeypatch.delenv("BACKTESTER_REPORTS_DIR", raising=False)
    at = AppTest.from_file(APP, default_timeout=120).run()
    _visit_every_page(at)
