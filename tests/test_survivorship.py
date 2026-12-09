"""Phase 9 tests: point-in-time membership, the v2 universe in the strategy and benchmark, and
the survivorship scripts end to end. Synthetic data only, plus the committed membership file
(no prices are read from data/, and nothing touches 2019+ real data).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import yaml

from backtester.benchmarks import equal_weight_benchmark, run_engine
from backtester.config import load_config, repo_path
from backtester.membership import Membership, Spell
from backtester.runstore import split_picks
from backtester.strategy import CrossSectionalMomentum, month_end_dates
from backtester.survivorship import (
    coverage_by_date,
    coverage_by_symbol,
    extra_symbols,
    gap_table,
    nonmember_picks,
)
from tests.engine_testkit import FRICTIONLESS, REALISTIC, random_walk_prices
from tests.test_evaluation import edit_config, script

D = date.fromisoformat
REAL_FILE = repo_path("data/constituents/pit/nifty100_intervals.csv")

# ----- Membership ---------------------------------------------------------------------------


def write_intervals(path: Path, rows: list[tuple[str, str, str, str]]) -> Path:
    """rows: (current_symbol, symbol_at_entry, start, end-or-empty)."""
    df = pd.DataFrame(rows, columns=["current_symbol", "symbol_at_entry", "start", "end"])
    df["company"] = df["current_symbol"] + " Ltd."
    df["start_is_index_start"] = False
    df.to_csv(path, index=False)
    return path


def test_spells_include_start_and_exclude_end(tmp_path: Path):
    m = Membership.from_csv(
        write_intervals(
            tmp_path / "i.csv",
            [
                ("AAA", "AAA", "2015-01-01", ""),
                ("BBB", "BBB", "2015-01-01", "2016-04-01"),
                ("BBB", "BBB", "2017-09-29", ""),  # left, then re-joined
                ("NEWCO", "OLDCO", "2016-04-01", ""),  # renamed: listed under today's ticker
            ],
        )
    )
    assert m.coverage_start == D("2015-01-01")
    assert m.is_member("BBB", D("2016-03-31")) and not m.is_member("BBB", D("2016-04-01"))
    assert not m.is_member("BBB", D("2017-09-28")) and m.is_member("BBB", D("2017-09-29"))
    assert not m.is_member("NEWCO", D("2016-03-31")) and m.is_member("NEWCO", D("2016-04-01"))
    assert not m.is_member("OLDCO", D("2016-04-01"))
    assert not m.is_member("NOPE", D("2016-01-01"))
    assert m.members(D("2016-06-01")) == {"AAA", "NEWCO"}
    assert m.symbols_between(D("2016-05-01"), D("2016-06-01")) == ["AAA", "NEWCO"]
    assert m.symbols == ("AAA", "BBB", "NEWCO")


def test_asking_before_coverage_is_an_error_not_a_no(tmp_path: Path):
    m = Membership.from_csv(write_intervals(tmp_path / "i.csv", [("AAA", "AAA", "2015-01-01", "")]))
    with pytest.raises(ValueError, match="only known from 2015-01-01"):
        m.is_member("AAA", D("2014-12-31"))


def test_demerger_dummies_are_dropped(tmp_path: Path):
    m = Membership.from_csv(
        write_intervals(
            tmp_path / "i.csv",
            [("AAA", "AAA", "2015-01-01", ""), ("SPUN", "DUMMYAAA", "2015-06-01", "2015-07-01")],
        )
    )
    assert m.symbols == ("AAA",)


def test_overlapping_spells_are_rejected():
    with pytest.raises(ValueError, match="overlapping"):
        Membership(
            [Spell("A", D("2015-01-01"), D("2016-01-01")), Spell("A", D("2015-06-01"))],
            D("2015-01-01"),
        )
    with pytest.raises(ValueError, match="not after start"):
        Spell("A", D("2015-01-01"), D("2015-01-01"))


def test_committed_file_matches_hand_checked_press_releases():
    """Three NSE press releases were checked by hand (docs/SURVIVORSHIP.md)."""
    m = Membership.from_csv(REAL_FILE)
    assert m.coverage_start == D("2015-01-01")
    checks = {
        # ind_prs21022018: effective 2 April 2018
        D("2018-04-02"): (
            ["GSKCONS", "GLAXO", "GLENMARK", "TATAPOWER", "TORNTPHARM"],
            ["ABCAPITAL", "GICRE", "GRASIM", "LTF", "SBILIFE"],  # L&TFH is LTF today
        ),
        # ind_prs28082018: effective 28 September 2018
        D("2018-09-28"): (
            ["CUMMINSIND", "EMAMILTD", "PFC", "PNB", "RECLTD"],
            ["BANDHANBNK", "BIOCON", "HDFCLIFE", "ICICIGI", "NIACL"],
        ),
        # ind_prs17022023_1: effective 31 March 2023
        D("2023-03-31"): (
            ["BANDHANBNK", "BIOCON", "GLAND", "MPHASIS", "PAYTM"],
            ["ABB", "AWL", "CANBK", "PAGEIND", "VBL"],
        ),
    }
    for eff, (removed, added) in checks.items():
        day_before = eff - pd.Timedelta(days=1)
        for s in removed:
            assert m.is_member(s, day_before) and not m.is_member(s, eff), (s, eff)
        for s in added:
            assert not m.is_member(s, day_before) and m.is_member(s, eff), (s, eff)


def test_committed_file_has_about_100_members_every_month():
    m = Membership.from_csv(REAL_FILE)
    for d in pd.date_range("2015-01-31", "2026-11-30", freq="ME"):
        n = len(m.members(d.date()))
        assert 100 <= n <= 104, (d, n)  # extras: Tata Motors DVR line (2016-2024)


# ----- strategy and benchmark with a point-in-time universe ---------------------------------

DAYS = pd.bdate_range("2009-01-01", "2011-12-30", name="date")
CAL = [d.date() for d in DAYS]


def rising(symbol: str, daily: float) -> pd.DataFrame:
    """A stock that rises steadily: higher ``daily`` = higher momentum, so rank is known."""
    df = random_walk_prices(symbol, DAYS, seed=sum(map(ord, symbol)))
    factor = (1 + daily) ** pd.Series(range(len(DAYS)), dtype=float).to_numpy()
    for c in ("open", "high", "low", "close"):
        df[c] = 100.0 * factor * (df[c] / df["close"]).to_numpy()
    return df


@pytest.fixture
def market() -> pd.DataFrame:
    # STAR has by far the best momentum but only joins the index on 1 Feb 2011.
    stocks = [("STAR", 0.004), ("A", 0.002), ("B", 0.0015), ("C", 0.001), ("D", 0.0005)]
    return pd.concat([rising(s, r) for s, r in stocks], ignore_index=True)


def members(spec: dict[str, tuple[str, str | None]]) -> Membership:
    return Membership(
        [Spell(s, D(a), D(b) if b else None) for s, (a, b) in spec.items()], D("2009-01-01")
    )


def run_momentum(prices, universe, settings=FRICTIONLESS, top_n=2):
    symbols = sorted(prices["symbol"].unique())
    strat = CrossSectionalMomentum(symbols, CAL, 12, 1, top_n, 5, universe=universe)
    portfolio, _ = run_engine(
        prices, CAL, symbols, strat, D("2010-01-01"), D("2011-12-30"), 1e6, settings,
        D("2009-01-01"),
    )  # fmt: skip
    return strat, portfolio


def picks_by_date(strat: CrossSectionalMomentum, top_n: int = 2) -> dict[date, list[str]]:
    return {d: sorted(s, key=lambda x: (-s[x], x))[:top_n] for d, s in strat.scores.items()}


@pytest.mark.parametrize("settings", [FRICTIONLESS, REALISTIC], ids=["frictionless", "realistic"])
def test_non_members_are_never_picked_and_joiners_are(market, settings):
    u = members({"STAR": ("2011-02-01", None), "A": ("2009-01-01", None),
                  "B": ("2009-01-01", None), "C": ("2009-01-01", None),
                  "D": ("2009-01-01", None)})  # fmt: skip
    strat, portfolio = run_momentum(market, u, settings)
    picks = picks_by_date(strat)
    for d, p in picks.items():
        assert all(u.is_member(s, d) for s in p), d
    # 31 Jan 2011 is the last signal before STAR joins; 28 Feb 2011 the first after.
    assert "STAR" not in picks[D("2011-01-31")] and picks[D("2011-01-31")] == ["A", "B"]
    assert picks[D("2011-02-28")] == ["STAR", "A"]
    star = [f.date for f in portfolio.fills if f.symbol == "STAR"]
    assert min(star) == D("2011-03-01")  # signal 28 Feb, filled at the next open


def test_membership_is_read_on_the_signal_date_not_later(market):
    """A stock joining the day AFTER a month-end must not be picked at that month-end."""
    u = members({"STAR": ("2011-02-01", None), **{s: ("2009-01-01", None) for s in "ABCD"}})
    strat, _ = run_momentum(market, u)
    assert "STAR" not in strat.scores[D("2011-01-31")]
    assert "STAR" in strat.scores[D("2011-02-28")]


def test_leavers_are_sold_at_the_next_rebalance(market):
    """A leaves the index mid-month: held until the month-end, then sold (not bought again)."""
    u = members({"A": ("2009-01-01", "2010-06-15"), **{s: ("2009-01-01", None) for s in "BCD"}})
    strat, portfolio = run_momentum(market, u)
    picks = picks_by_date(strat)
    assert "A" in picks[D("2010-05-31")] and "A" not in picks[D("2010-06-30")]
    a_fills = [f for f in portfolio.fills if f.symbol == "A"]
    last = max(f.date for f in a_fills)
    assert last == D("2010-07-01")  # signal 30 Jun, filled at next open
    assert a_fills[-1].quantity > 0 and str(a_fills[-1].side).endswith("SELL")


def test_universe_with_everyone_changes_nothing(market):
    """Membership that always includes every stock must reproduce v1 exactly."""
    u = members({s: ("2009-01-01", None) for s in ["STAR", *"ABCD"]})
    s1, p1 = run_momentum(market, None, REALISTIC)
    s2, p2 = run_momentum(market, u, REALISTIC)
    assert s1.scores == s2.scores
    pd.testing.assert_frame_equal(p1.equity_frame(), p2.equity_frame())


def test_equal_weight_holds_only_members(market):
    u = members({"STAR": ("2011-02-01", None), "A": ("2009-01-01", "2010-06-15"),
                 **{s: ("2009-01-01", None) for s in "BCD"}})  # fmt: skip
    symbols = sorted(market["symbol"].unique())
    dates = [d for d in month_end_dates(CAL) if d >= D("2010-01-29")]
    ew = equal_weight_benchmark(
        market, CAL, symbols, dates, D("2010-01-01"), D("2011-12-30"), 1e6, FRICTIONLESS, u
    )
    bought_star = [f.date for f in ew.fills if f.symbol == "STAR"]
    assert min(bought_star) == D("2011-03-01")  # first rebalance after joining, next open
    a_dates = [f.date for f in ew.fills if f.symbol == "A"]
    assert max(a_dates) == D("2010-07-01")  # sold at the first rebalance after leaving


# ----- report helpers -----------------------------------------------------------------------


def test_coverage_and_nonmember_picks_by_hand():
    u = members({"A": ("2009-01-01", None), "B": ("2009-01-01", "2010-01-04"),
                 "GONE": ("2009-01-01", None)})  # fmt: skip
    days = [D("2010-01-01"), D("2010-01-04"), D("2010-01-05")]
    prices = pd.DataFrame(
        {"date": pd.to_datetime(["2010-01-01", "2010-01-04", "2010-01-01"]),
         "symbol": ["A", "A", "B"]}
    )  # fmt: skip
    by_sym = coverage_by_symbol(u, prices, days, days[0], days[-1]).set_index("symbol")
    assert by_sym.loc["A", "status"] == "partial" and by_sym.loc["A", "days_with_bar"] == 2
    assert by_sym.loc["B", "status"] == "full" and by_sym.loc["B", "member_days"] == 1
    assert by_sym.loc["GONE", "status"] == "none"
    by_date = coverage_by_date(u, prices, days).set_index("date")
    assert by_date.loc[D("2010-01-01"), "members"] == 3
    assert by_date.loc[D("2010-01-01"), "missing"] == "GONE"
    assert by_date.loc[D("2010-01-05"), "missing"] == "A, GONE"

    reb = pd.DataFrame({"picks": ["A, B", "A, B"]}, index=pd.to_datetime(days[:2]))
    out = nonmember_picks(reb, u)
    assert out["non_members"].tolist() == [0, 1] and out["non_member_symbols"][1] == "B"
    assert extra_symbols(u, ["A", "X"]) == ["B", "GONE"]


def test_gap_is_v1_minus_v2():
    v1 = {"strategy": {"cagr": 0.30, "sharpe": 1.2}, "nifty100": {"cagr": 0.10}}
    v2 = {"strategy": {"cagr": 0.22, "sharpe": 1.0}, "nifty100": {"cagr": 0.10}}
    g = gap_table(v1, v2).set_index(["series", "metric"])
    assert g.loc[("Momentum", "CAGR"), "v1_minus_v2"] == pytest.approx(0.08)
    assert g.loc[("Momentum", "Sharpe"), "v1_minus_v2"] == pytest.approx(0.2)
    assert g.loc[("Nifty 100 index", "CAGR"), "v1_minus_v2"] == 0
    assert pd.isna(g.loc[("Momentum", "Max drawdown"), "v1_minus_v2"])


# ----- scripts end to end --------------------------------------------------------------------

IN_SAMPLE_END = "2011-12-30"


@pytest.fixture
def v2_world(tmp_path: Path) -> Path:
    """v1 = 12 stocks (today's list); 4 ex-members, one with no prices; membership from 2010."""
    days = pd.bdate_range("2009-01-01", "2013-06-28", name="date")
    v1 = [f"S{i:02d}" for i in range(12)]
    pd.concat([random_walk_prices(s, days, seed=500 + i) for i, s in enumerate(v1)],
              ignore_index=True).to_parquet(tmp_path / "prices.parquet", index=False)  # fmt: skip
    extra_raw = pd.concat(
        [random_walk_prices(s, days, seed=900 + i) for i, s in enumerate(["X1", "X2", "X3"])],
        ignore_index=True,
    )
    (tmp_path / "raw").mkdir()
    extra_raw.to_parquet(tmp_path / "raw" / "extra.parquet", index=False)
    pd.DataFrame({"date": days}).to_parquet(tmp_path / "calendar.parquet", index=False)
    random_walk_prices("^CNX100", days, seed=7).to_parquet(tmp_path / "index.parquet", index=False)

    # Members: S00-S07 throughout; S08-S11 join in 2011 (in v1 only through hindsight);
    # X1-X3 and GONE (no prices) are members early and drop out.
    rows = [(s, s, "2010-01-01", "") for s in v1[:8]]
    rows += [(s, s, "2011-07-01", "") for s in v1[8:]]
    rows += [
        ("X1", "X1", "2010-01-01", "2011-07-01"),
        ("X2", "X2", "2010-01-01", "2012-09-28"),
        ("X3", "OLDX3", "2010-01-01", "2011-07-01"),  # renamed since: listed as X3
        ("GONE", "GONE", "2010-01-01", "2011-07-01"),  # no prices anywhere
        ("SPUN", "DUMMYS00", "2010-03-01", "2010-04-01"),  # demerger dummy: dropped
    ]
    write_intervals(tmp_path / "intervals.csv", rows)

    data_cfg = load_config("config/data.yaml")
    data_cfg["universe"]["pit_membership_csv"] = str(tmp_path / "intervals.csv")
    for key, val in {
        "clean_prices": "prices.parquet", "calendar": "calendar.parquet",
        "clean_index": "index.parquet", "raw_prices_v2_extra": "raw/extra.parquet",
        "clean_prices_v2": "prices_v2.parquet", "quality_report_v2": "dq_v2.csv",
    }.items():  # fmt: skip
        data_cfg["paths"][key] = str(tmp_path / val)
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg))

    cfg = load_config("config/backtest.yaml")
    cfg.update(
        data_config=str(tmp_path / "data.yaml"),
        warmup_start="2009-01-01", start="2010-01-01", end=IN_SAMPLE_END,
        in_sample_end=IN_SAMPLE_END,
        out_of_sample={"warmup_start": "2011-01-03", "start": "2012-01-02", "end": "2013-06-28"},
        reporting={**cfg["reporting"], "runs_dir": str(tmp_path / "runs")},
        evaluation={
            "reports_dir": str(tmp_path / "reports"),
            "freeze_file": str(tmp_path / "evaluation" / "frozen_rules.json"),
            "oos_log": str(tmp_path / "evaluation" / "oos_log.json"),
        },
        survivorship={
            "reports_dir": str(tmp_path / "reports" / "survivorship"),
            "in_sample": {"warmup_start": "2009-01-01", "start": "2010-01-01",
                          "end": IN_SAMPLE_END},
            "oos_log": str(tmp_path / "evaluation" / "survivorship_oos_log.json"),
        },
    )  # fmt: skip
    path = tmp_path / "backtest.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def clean_v2(world: Path):
    import subprocess
    import sys

    data_yaml = str(world.parent / "data.yaml")
    return subprocess.run(
        [sys.executable, str(repo_path("scripts/clean_v2_data.py")), "--config", data_yaml],
        capture_output=True, text=True, cwd=repo_path("."),
    )  # fmt: skip


def report_dirs(world: Path) -> list[Path]:
    d = world.parent / "reports" / "survivorship"
    return sorted(d.iterdir()) if d.exists() else []


def test_clean_v2_keeps_v1_rows_unchanged(v2_world: Path):
    result = clean_v2(v2_world)
    assert result.returncode == 0, result.stderr
    assert "GONE" in result.stdout  # reported as having no price data
    tmp = v2_world.parent
    v1 = pd.read_parquet(tmp / "prices.parquet")
    v2 = pd.read_parquet(tmp / "prices_v2.parquet")
    assert set(v2["symbol"]) == set(v1["symbol"]) | {"X1", "X2", "X3"}
    back = v2[v2["symbol"].isin(v1["symbol"].unique())].sort_values(["symbol", "date"])
    pd.testing.assert_frame_equal(
        back.reset_index(drop=True), v1.sort_values(["symbol", "date"]).reset_index(drop=True),
        check_dtype=False,
    )  # fmt: skip
    meta = json.loads((tmp / "prices_v2.meta.json").read_text())
    assert meta["extra_symbols"] == ["X1", "X2", "X3"]


def test_in_sample_survivorship_end_to_end(v2_world: Path):
    assert clean_v2(v2_world).returncode == 0
    result = script("run_survivorship.py", v2_world, "--window", "in-sample")
    assert result.returncode == 0, result.stderr
    runs = sorted((v2_world.parent / "runs").iterdir())
    assert [r.name.split("_", 2)[2] for r in runs] == [
        "surv-v1-momentum-12-1-top10", "surv-v2-momentum-12-1-top10",
    ]  # fmt: skip
    v2_manifest = json.loads((runs[1] / "manifest.json").read_text())
    assert v2_manifest["universe"]["kind"] == "v2_point_in_time"
    assert any("point-in-time" in n for n in v2_manifest["notes"])
    assert json.loads((runs[0] / "manifest.json").read_text())["universe"]["kind"] == (
        "v1_current_list"
    )
    (rep,) = report_dirs(v2_world)
    for f in ("gap.csv", "coverage_by_symbol.csv", "coverage_by_date.csv",
              "v1_nonmember_picks.csv", "v1_vs_v2.png", "summary.md", "manifest.json"):  # fmt: skip
        assert (rep / f).exists(), f
    cov = pd.read_csv(rep / "coverage_by_symbol.csv").set_index("symbol")
    assert cov.loc["GONE", "status"] == "none" and "SPUN" not in cov.index
    # Every v2 pick (strategy) was an index member on its signal date.
    u = Membership.from_csv(v2_world.parent / "intervals.csv")
    reb = pd.read_csv(runs[1] / "rebalances.csv", parse_dates=["date"]).set_index("date")
    for d, picks in reb["picks"].items():
        assert all(u.is_member(s, d.date()) for s in split_picks(picks)), d
    # v1 really did pick stocks before they joined (S08-S11 join in July 2011), so the
    # comparison measures something; the bias report says so.
    v1_out = pd.read_csv(rep / "v1_nonmember_picks.csv")
    assert v1_out["non_members"].sum() > 0
    gap = pd.read_csv(rep / "gap.csv").set_index(["series", "metric"])
    assert gap.loc[("Nifty 100 index", "CAGR"), "v1_minus_v2"] == 0
    assert "GONE" in (rep / "summary.md").read_text()


def test_in_sample_refuses_out_of_sample_dates(v2_world: Path):
    edit_config(v2_world, survivorship={"in_sample": {"warmup_start": "2011-01-03",
                "start": "2012-01-02", "end": "2013-06-28"}})  # fmt: skip
    result = script("run_survivorship.py", v2_world, "--window", "in-sample")
    assert result.returncode == 1 and "Refusing" in result.stderr


def oos_ready(world: Path) -> None:
    assert clean_v2(world).returncode == 0
    assert script("freeze_rules.py", world, "--yes").returncode == 0
    r = script("run_out_of_sample.py", world, "--yes")
    assert r.returncode == 0, r.stderr


def surv_log(world: Path) -> list[dict]:
    p = world.parent / "evaluation" / "survivorship_oos_log.json"
    return json.loads(p.read_text()) if p.exists() else []


def test_oos_needs_the_one_time_run_first(v2_world: Path):
    assert clean_v2(v2_world).returncode == 0
    assert script("freeze_rules.py", v2_world, "--yes").returncode == 0
    result = script("run_survivorship.py", v2_world, "--window", "out-of-sample", "--yes")
    assert result.returncode == 1 and "No completed one-time" in result.stderr
    assert surv_log(v2_world) == []


def test_oos_survivorship_runs_once_reusing_the_saved_v1_run(v2_world: Path):
    oos_ready(v2_world)
    (v1_run,) = sorted((v2_world.parent / "runs").iterdir())
    first = script("run_survivorship.py", v2_world, "--window", "out-of-sample", "--yes")
    assert first.returncode == 0, first.stderr
    runs = sorted((v2_world.parent / "runs").iterdir())
    assert len(runs) == 2  # v1 was NOT re-run; only v2 was added
    v2_run = next(r for r in runs if r != v1_run)
    assert v2_run.name.endswith("surv-v2-momentum-12-1-top10")
    manifest = json.loads((v2_run / "manifest.json").read_text())
    assert manifest["out_of_sample"] is True and manifest["v1_run"] == v1_run.name
    log = surv_log(v2_world)
    assert [e["status"] for e in log] == ["completed"] and log[0]["run_id"] == v2_run.name
    (rep,) = report_dirs(v2_world)
    assert json.loads((rep / "manifest.json").read_text())["v1_run"] == v1_run.name

    again = script("run_survivorship.py", v2_world, "--window", "out-of-sample", "--yes")
    assert again.returncode == 1 and "already been attempted" in again.stderr
    assert len(surv_log(v2_world)) == 1

    rebuilt = script("run_survivorship.py", v2_world, "--window", "out-of-sample",
                     "--rebuild-report", v2_run.name)  # fmt: skip
    assert rebuilt.returncode == 0, rebuilt.stderr
    assert len(report_dirs(v2_world)) == 2 and len(surv_log(v2_world)) == 1
    assert len(list((v2_world.parent / "runs").iterdir())) == 2


def test_oos_survivorship_refuses_changed_rules(v2_world: Path):
    oos_ready(v2_world)
    edit_config(v2_world, momentum={"top_n": 5})
    result = script("run_survivorship.py", v2_world, "--window", "out-of-sample", "--yes")
    assert result.returncode == 1 and "frozen rules" in result.stderr
    assert surv_log(v2_world) == []


def test_oos_survivorship_refuses_if_v1_prices_changed(v2_world: Path):
    oos_ready(v2_world)
    p = v2_world.parent / "prices.parquet"
    df = pd.read_parquet(p)
    df.loc[0, "close"] *= 1.01
    df.to_parquet(p, index=False)
    result = script("run_survivorship.py", v2_world, "--window", "out-of-sample", "--yes")
    assert result.returncode == 1 and "SHA-256 differs" in result.stderr
    assert surv_log(v2_world) == []


def test_real_config_survivorship_sections():
    cfg = load_config("config/backtest.yaml")
    data_cfg = load_config(cfg["data_config"])
    s = cfg["survivorship"]["in_sample"]
    assert str(s["end"]) <= str(cfg["in_sample_end"])
    m = Membership.from_csv(repo_path(data_cfg["universe"]["pit_membership_csv"]))
    assert D(str(s["start"])) >= m.coverage_start
    assert D(str(cfg["out_of_sample"]["start"])) >= m.coverage_start
    v2_paths = {"raw_prices_v2_extra", "clean_prices_v2", "quality_report_v2"}
    v1_paths = {"raw_prices", "clean_prices", "calendar", "clean_index"}
    assert not {data_cfg["paths"][k] for k in v2_paths} & {data_cfg["paths"][k] for k in v1_paths}
