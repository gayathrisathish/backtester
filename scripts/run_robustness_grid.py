"""Phase 8 robustness grid: the momentum rules at every lookback x top-N setting, in-sample.

Usage (from the repo root):
    uv run python scripts/run_robustness_grid.py

Settings come from `robustness_grid` in config/backtest.yaml (lookback {6, 9, 12} x top N
{5, 10, 20}); everything else (skip month, costs, dates, eligibility) is the main config.
In-sample only: it refuses an `end` after `in_sample_end`, and 2019+ prices are never read.

Output:
- one normal run folder per setting in runs/ (named grid-momentum-<lb>-1-top<n>), so each can
  be opened in the dashboard;
- one summary folder in reports/evaluation/<timestamp>_robustness-grid/: grid.csv,
  spread.csv, grid.png (four heatmaps), summary.md, manifest.json.

This is a robustness check, NOT a search: the main rules stay 12-1 top 10 whatever the grid
shows. The summary marks that setting and reports the spread across all of them.
"""

import argparse
import sys
from datetime import date

from backtester.config import load_config, repo_path
from backtester.evaluation import (
    grid_spread,
    grid_table,
    markdown_table,
    pct,
    plot_grid,
    run_ids,
    save_summary,
)
from backtester.experiment import (
    BenchmarkCache,
    OutOfSampleError,
    Period,
    check_in_sample,
    fail,
    load_market_data,
    momentum_name,
    run_momentum_experiment,
)


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    period = Period.in_sample(cfg)
    try:
        check_in_sample(period, date.fromisoformat(str(cfg["in_sample_end"])))
        market = load_market_data(data_cfg, period)
    except (OutOfSampleError, FileNotFoundError) as exc:
        return fail(str(exc))

    grid = cfg["robustness_grid"]
    base = cfg["momentum"]
    baseline = (int(base["lookback_months"]), int(base["top_n"]))
    cache = BenchmarkCache()  # the equal-weight benchmark is identical for every cell
    results = {}
    cells = [(int(lb), int(n)) for lb in grid["lookback_months"] for n in grid["top_n"]]
    for i, (lb, n) in enumerate(cells, start=1):
        m = {**base, "lookback_months": lb, "top_n": n}
        print(f"[{i}/{len(cells)}] lookback {lb}, top {n} ...", flush=True)
        results[(lb, n)] = run_momentum_experiment(
            cfg,
            data_cfg,
            market=market,
            period=period,
            momentum=m,
            name=momentum_name(m, prefix="grid"),
            command=" ".join(["scripts/run_robustness_grid.py", *sys.argv[1:]]),
            extra_notes=[
                f"Robustness grid cell (lookback {lb}, top {n}); the frozen rules are "
                f"lookback {baseline[0]}, top {baseline[1]}. Not a candidate for selection."
            ],
            manifest_extra={"evaluation": {"kind": "robustness_grid", "cell": [lb, n]}},
            benchmark_cache=cache,
        )

    table = grid_table(results)
    spread = grid_spread(table)
    first = next(iter(results.values()))
    ew_cagr, nifty_cagr = table["ew_cagr"].iloc[0], table["nifty_cagr"].iloc[0]
    beats_ew = int((table["cagr_minus_ew"] > 0).sum())
    beats_nifty = int((table["cagr_minus_nifty"] > 0).sum())

    shown = table.assign(
        setting=[
            f"{lb}-1, top {n}" for lb, n in zip(table.lookback_months, table.top_n, strict=True)
        ],
        CAGR=table["cagr"].map(pct),
        Sharpe=table["sharpe"].map("{:.2f}".format),
        MaxDD=table["max_drawdown"].map(pct),
        Turnover=table["annual_turnover"].map("{:.0%}".format),
        vs_EW=table["cagr_minus_ew"].map(lambda x: pct(x, signed=True)),
    )[["setting", "CAGR", "Sharpe", "MaxDD", "Turnover", "vs_EW"]]
    shown.loc[
        (table["lookback_months"] == baseline[0]) & (table["top_n"] == baseline[1]), "setting"
    ] += " (frozen)"
    p = first.period
    summary_md = "\n".join(
        [
            f"# Robustness grid, in-sample {p.start} to {p.end}",
            "",
            f"Momentum with costs, {first.universe_size} stocks. Frozen rules: lookback "
            f"{baseline[0]}, top {baseline[1]} (fixed by the spec before this grid was run).",
            f"Equal-weight universe CAGR {pct(ew_cagr)}, "
            f"Nifty 100 (price index) {pct(nifty_cagr)}.",
            "",
            markdown_table(shown),
            "",
            f"- CAGR ranges from {pct(spread.loc['cagr', 'min'])} to "
            f"{pct(spread.loc['cagr', 'max'])} (median {pct(spread.loc['cagr', 'median'])}).",
            f"- Sharpe ranges from {spread.loc['sharpe', 'min']:.2f} to "
            f"{spread.loc['sharpe', 'max']:.2f}.",
            f"- {beats_ew} of {len(table)} settings beat the equal-weight universe; "
            f"{beats_nifty} of {len(table)} beat the Nifty 100 price index.",
            "",
            "Read this as: do the conclusions depend on one setting? Not: which setting is best.",
            "Same caveats as every run: survivorship bias (today's constituents), placeholder "
            "costs, Sharpe at 0% risk-free, Nifty 100 without dividends.",
            "",
            "Run folders: " + ", ".join(run_ids(list(results.values()))),
            "",
        ]
    )
    out = save_summary(
        repo_path(cfg["evaluation"]["reports_dir"]),
        "robustness-grid",
        tables={"grid.csv": table, "spread.csv": spread.reset_index(names="metric")},
        summary_md=summary_md,
        manifest={
            "period": {"start": str(p.start), "end": str(p.end)},
            "grid": grid,
            "frozen_setting": list(baseline),
            "runs": run_ids(list(results.values())),
        },
    )
    plot_grid(table, baseline, f"Robustness grid, {p.start.year}-{p.end.year} (in-sample)",
              out / "grid.png")  # fmt: skip
    print()
    print(shown.to_string(index=False))
    print(f"\n{beats_ew}/{len(table)} settings beat equal weight ({pct(ew_cagr)} CAGR).")
    print(f"Saved summary: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
