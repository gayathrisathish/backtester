# Dashboard: browse and compare saved runs

Code: `dashboard/app.py` (the page) and `src/backtester/runstore.py` (reading run folders,
tested in `tests/test_runstore.py`). Built with Streamlit (pages in pure Python) and Plotly
(interactive charts: hover, zoom, range buttons).

## Start it

From the repo root (`~/code/backtester`):

```
uv sync                                   # once, installs streamlit + plotly
uv run python scripts/run_momentum.py     # makes a run folder, if you have none yet
uv run streamlit run dashboard/app.py     # opens http://localhost:8501 in your browser
```

Stop it with Ctrl+C in the terminal. After saving a new run while it is open, press
**Reload runs** in the sidebar.

It reads `reporting.runs_dir` from `config/backtest.yaml` (`runs/`). To point it somewhere
else: `BACKTESTER_RUNS_DIR=/path/to/runs uv run streamlit run dashboard/app.py`.

## What is on it

| Part | Shows |
|---|---|
| Header | strategy, period, universe size, in-sample badge, costs or frictionless, git commit, a warning if the code had uncommitted changes |
| Metric tiles | CAGR, Sharpe (rf 0%), volatility, max drawdown, end value, turnover, costs, each with the difference vs equal weight (EW) and Nifty 100 |
| Performance | equity curves (log or linear, 1Y/3Y/5Y/All), worst drawdown shaded, drawdown chart, full metrics table |
| Returns | monthly heatmap for any series, best / worst / median month, calendar-year bars, trailing 12-month return |
| Holdings | slider over rebalances: the picks in rank order with share counts (rebuilt from the trade log), what was added and sold, eligible count; most-held stocks; who was held when |
| Trades | filter by symbol, side and dates; totals; download as CSV |
| Costs & turnover | turnover per rebalance, cumulative fees vs slippage, costs by year |
| Compare runs | strategy curves of up to 8 runs, metrics side by side, and only the settings that differ |
| Run details | the caveat notes, the command to reproduce the run, config.yaml, manifest.json, the saved PNGs |

## Why it is built this way

- **A viewer, not a lab.** It has no parameter controls and never runs a backtest or reads
  price data: every number comes from a run folder that a script produced, with its config and
  commit saved beside it. So it cannot be used to tune the strategy (CLAUDE.md).
- **Out-of-sample stays hidden.** A run whose end date is after its own config's
  `in_sample_end` (or whose dates are unknown) is hidden unless you switch on "Show runs past
  the in-sample end". It only hides saved runs; nothing here can create one.
- **Same colours as the PNGs** (strategy blue, equal weight orange, Nifty 100 green), checked
  for colour-blind separation; every line is also named in the legend and tooltip.
- **Caveats travel with the numbers:** Sharpe at 0% risk-free, placeholder cost rates,
  survivorship bias and the price-index handicap are shown on the page, not only in docs.
- **Logic outside the page.** Everything that computes something (year returns, positions from
  trades, picks per rebalance, config differences) is in `runstore.py` and unit-tested; the
  page is layout only. `tests/test_runstore.py` also loads the page itself with Streamlit's
  test runner and checks every tab renders.

## Later: a public demo link

Streamlit Community Cloud can host it for free from the GitHub repo. It would show the runs
committed under `runs/` (the price data is not in git, and the dashboard doesn't need it).
Not set up yet: commit the in-sample runs you want to show first.
