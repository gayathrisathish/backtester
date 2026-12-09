# Dashboard: the results, and every run behind them

A Streamlit app (pages in pure Python) with Plotly charts (hover, zoom, range buttons). It reads
the saved run folders in `runs/` and the Phase 8/9 summaries in `reports/`. Both are in git, so
it works on a fresh clone without downloading any price data.

## Start it

From the repo root (`~/code/backtester`):

```
uv sync                                   # once, installs streamlit + plotly
uv run streamlit run dashboard/app.py     # opens http://localhost:8501 in your browser
```

Stop it with Ctrl+C in the terminal. After saving a new run while it is open, press **Reload**
on the Run explorer page.

Overrides: `BACKTESTER_RUNS_DIR=/path/to/runs` and `BACKTESTER_REPORTS_DIR=/path/to/reports`.
Otherwise it uses `reporting.runs_dir`, `evaluation.reports_dir` and `survivorship.reports_dir`
from `config/backtest.yaml`.

## Pages

| Page | Shows |
|---|---|
| **Overview** | The story in one screen: CAGR in-sample → out-of-sample → out-of-sample without survivorship bias, each against equal weight and Nifty 100; the four checks (robustness grid, costs ×2, 2020, survivorship) as one number each; the out-of-sample equity curves on both universes; how the engine works; caveats |
| **Run explorer** | Any saved run: badges (in/out-of-sample, costs, universe, commit), six headline tiles with differences vs both benchmarks, then tabs: Performance (equity, drawdown, all metrics), Returns (monthly heatmap, calendar years, trailing 12 months), Holdings (picks at any rebalance, most-held stocks, who was held when), Trading & costs (turnover, costs by year, filterable trade log with CSV download), Reproduce (command, caveats, config, manifest) |
| **Robustness** | Phase 8: the 3×3 lookback × top-N grid as a heatmap (frozen cell outlined) plus risk/return scatter and table; costs ×1 vs ×2; the 2020 crash and rebound windows, month-by-month gap vs equal weight, and the picks through 2020 |
| **Survivorship** | Phase 9, out-of-sample or in-sample window: v1 (today's list) vs v2 (point-in-time) tiles, equity curves, CAGR bars, how many picks weren't index members at the time, data coverage, the full gap table |
| **Compare runs** | Up to 7 runs: strategy curves, metrics side by side, and only the settings that differ |

## Why it is built this way

- **A viewer, not a lab.** No parameter controls; it never runs a backtest or reads price data.
  Every number comes from a folder that a script produced, with its config and commit beside
  it, so the dashboard cannot be used to tune the strategy (CLAUDE.md).
- **Out-of-sample runs are shown, labelled.** Until the one-time out-of-sample run existed,
  runs past `in_sample_end` were hidden behind a toggle. Now that Phase 8 is done and the
  result is part of the story, they are listed normally and carry an "Out-of-sample" badge.
  The dashboard still cannot create one.
- **Overview first.** A visitor (or interviewer) sees the honest result before the flattering
  one: the in-sample number, then what happened out-of-sample, then what was left after
  removing survivorship bias. The biased line is drawn grey and dashed so the eye lands on
  the honest one.
- **Nothing typed in by hand.** Every figure on the Overview is read from `runs/` or
  `reports/`. If a run or report is missing, that card says so instead of showing a stale
  number.
- **One look everywhere.** `.streamlit/config.toml` sets the theme (off-white page, one blue
  accent, system sans font, 10 px radius). `dashboard/common.py` holds the series colours
  (same as the saved PNGs: strategy blue, equal weight orange, Nifty 100 green, a colour-blind
  checked order), a shared Plotly template, number formats (₹ lakh/crore, Indian digit
  grouping, true minus signs) and the card/tile helpers. Every line is also named in the
  legend or at its end, so colour never carries identity alone.
- **Caveats travel with the numbers:** placeholder cost rates, Sharpe at 0% risk-free,
  survivorship, the price-index handicap and the 2015 start of point-in-time data are on the
  pages, not only in docs.
- **Logic outside the pages.** Everything that computes something (run titles, which runs are
  the headline ones, reading reports, year returns, positions from trades, picks per
  rebalance, config differences) is in `src/backtester/runstore.py` and unit-tested. The pages
  are layout only. `tests/test_runstore.py` also opens every page with Streamlit's test runner,
  on synthetic runs, on an empty folder, and on the real runs committed in the repo.

## Code layout

```
dashboard/app.py          page config, theme CSS, top navigation
dashboard/common.py       palette, CSS, formats, chart template, cached loading
dashboard/views/          overview.py, explorer.py, robustness.py, survivorship.py, compare.py
.streamlit/config.toml    the theme
```

## Later: a public demo link

Streamlit Community Cloud can host it for free from the GitHub repo: point it at
`dashboard/app.py`. The runs and reports it needs are already committed.
