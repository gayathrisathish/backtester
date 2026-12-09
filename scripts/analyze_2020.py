"""Phase 8: the 2020 crash-and-rebound check (momentum crash risk), from the saved OOS run.

Usage (from the repo root), after scripts/run_out_of_sample.py:
    uv run python scripts/analyze_2020.py                 # the latest out-of-sample run
    uv run python scripts/analyze_2020.py --run runs/<folder>

It reads the run folder only (equity.csv, rebalances.csv): no backtest, no prices, so it can
be re-run freely without touching the one-time rule. Settings: `analysis_2020` in
config/backtest.yaml. The crash peak and trough are found in the Nifty 100 inside the search
window; the same dates are applied to all three series.

Output in reports/evaluation/<timestamp>_2020-check/: windows.csv (fall, rebounds, full year
per series), monthly.csv, rebalances.csv (who was held, what changed), drawdowns.csv,
2020.png and summary.md.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from backtester.config import load_config, repo_path
from backtester.crash_check import (
    find_crash,
    monthly_in_year,
    plot_year,
    rebalances_in_year,
    window_returns,
    year_drawdowns,
)
from backtester.evaluation import markdown_table, pct, save_summary
from backtester.experiment import fail
from backtester.runstore import list_runs, load_run


def latest_oos_run(runs_dir: Path) -> Path | None:
    """Newest run folder made by run_out_of_sample.py."""
    runs, _ = list_runs(runs_dir)
    for r in runs:  # newest first
        manifest = json.loads((r.path / "manifest.json").read_text())
        if manifest.get("evaluation", {}).get("kind") == "out_of_sample":
            return r.path
    return None


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    parser.add_argument("--run", default="", help="run folder (default: latest OOS run)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    a = cfg["analysis_2020"]
    year = int(a["year"])
    runs_dir = repo_path(cfg["reporting"]["runs_dir"])
    run_dir = repo_path(args.run) if args.run else latest_oos_run(runs_dir)
    if run_dir is None or not (run_dir / "manifest.json").exists():
        return fail(
            "No out-of-sample run found. The 2020 check needs the one-time run from "
            "scripts/run_out_of_sample.py (2020 is out-of-sample data)."
        )
    run = load_run(run_dir)
    eq = run.equity
    if eq.index[0] > pd.Timestamp(year, 1, 31) or eq.index[-1] < pd.Timestamp(year, 12, 31):
        return fail(f"{run_dir.name} does not cover {year} ({eq.index[0]:%Y-%m-%d} to "
                    f"{eq.index[-1]:%Y-%m-%d}).")  # fmt: skip
    if "nifty100" not in eq:
        return fail(f"{run_dir.name} has no nifty100 series to date the crash from.")

    try:
        crash = find_crash(
            eq["nifty100"],
            date.fromisoformat(str(a["crash_search_start"])),
            date.fromisoformat(str(a["crash_search_end"])),
            [int(k) for k in a["rebound_months"]],
        )
    except ValueError as exc:
        return fail(str(exc))
    windows = window_returns(eq, crash, year)
    monthly = monthly_in_year(eq, year)
    reb = rebalances_in_year(run.rebalances, year)
    dd = year_drawdowns(eq, year).rename("max_drawdown_in_year").to_frame()

    labels = run.labels
    cols = [c for c in ("strategy", "equal_weight", "nifty100") if c in windows]
    shown = windows[cols].map(pct).rename(columns=labels)
    if "strategy_minus_ew" in windows:
        shown["Momentum minus EW"] = windows["strategy_minus_ew"].map(lambda x: pct(x, True))
    shown = shown.reset_index()
    worst = monthly["strategy_minus_ew"].idxmin() if "strategy_minus_ew" in monthly else None
    lines = [
        f"# {year}: crash and rebound check ({run_dir.name})",
        "",
        f"Crash dates found in the Nifty 100 between {a['crash_search_start']} and "
        f"{a['crash_search_end']}: peak {crash.peak:%d %b %Y}, trough {crash.trough:%d %b %Y}. "
        "Same dates for every series.",
        "",
        markdown_table(shown),
        "",
        "Max drawdown within the year: "
        + ", ".join(f"{labels.get(k, k)} {pct(v)}" for k, v in dd["max_drawdown_in_year"].items()),
    ]
    if worst is not None:
        lines.append(
            f"Worst month vs equal weight: {worst} "
            f"({pct(monthly.loc[worst, 'strategy_minus_ew'], True)})."
        )
    lines += [
        "",
        "What to look for (momentum crash): a much weaker rebound than equal weight right after "
        "the trough, because last year's winners are held while last year's losers bounce. "
        "Monthly rebalancing means the portfolio only changes at month-ends: see "
        "rebalances.csv for what was held through March-June.",
        "",
        "Caveats as in the run: survivorship bias, placeholder costs, Nifty 100 price index.",
        "",
    ]
    out = save_summary(
        repo_path(cfg["evaluation"]["reports_dir"]),
        f"{year}-check",
        tables={
            "windows.csv": windows.reset_index(),
            "monthly.csv": monthly.reset_index(),
            "rebalances.csv": reb,
            "drawdowns.csv": dd.reset_index(names="series"),
        },
        summary_md="\n".join(lines),
        manifest={
            "run": run_dir.name,
            "analysis": a,
            "peak": f"{crash.peak:%Y-%m-%d}",
            "trough": f"{crash.trough:%Y-%m-%d}",
            "rebound_ends": {k: f"{v:%Y-%m-%d}" for k, v in crash.rebound_ends.items()},
        },
    )
    plot_year(eq, crash, year, labels, out / f"{year}.png")
    print(shown.to_string(index=False))
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
