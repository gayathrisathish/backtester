# Phase 7: metrics, benchmarks, plots and saved runs

Code: `src/backtester/metrics.py`, `benchmarks.py`, `reporting.py`; run with
`scripts/run_momentum.py` (its steps live in `experiment.py`, shared with the Phase 8 scripts in
docs/EVALUATION.md). Settings: the `reporting` section of `config/backtest.yaml`.

```
uv run python scripts/run_momentum.py                     # with costs (placeholder rates)
uv run python scripts/run_momentum.py --frictionless      # no costs, no slippage, fractions
uv run python scripts/run_momentum.py --name first-look   # adds a label to the folder name
```

Each command runs three things over the same trading days, from the same ₹10,00,000, and
saves one folder under `runs/`. It still refuses any end date after `in_sample_end`.

## The three series

| Series | What it is | Why |
|---|---|---|
| `strategy` | 12-1 momentum, top 10, equal weight, monthly (Phase 6) | The thing being tested. |
| `equal_weight` | Every stock in the same universe at 1/N, run through the same engine with the same costs, slippage, whole shares, and on the strategy's own signal dates | The "no skill" portfolio. Same universe (so survivorship bias hits both), same costs, same days in cash at the start: the gap between the two is stock selection alone. |
| `nifty100` | The Nifty 100 index (^CNX100), rebased to the starting capital | What a passive investor would have got. It is a **price** index (no dividends), while the stock prices are dividend-adjusted, so it is handicapped by about 1-1.5% a year; it also pays no costs. Both caveats are written into every run's `manifest.json`. |

The index is invested from the first day; the two engine portfolios sit in cash until the first
momentum signal (end of January 2010), as decided in Phase 6.

## Metrics (all fractions: 0.12 = 12%)

| Metric | Definition | Note |
|---|---|---|
| `total_return` | end / start - 1 | |
| `cagr` | (end / start) ^ (1 / years) - 1, years = calendar days / 365.25 | Calendar time, so it does not depend on the number of trading days in a year. |
| `annualized_volatility` | std of daily returns (ddof=1) x sqrt(252) | 252 is the usual convention (`periods_per_year` in config). NSE has ~245-250 trading days a year, a ~1% difference. |
| `sharpe` | mean(daily return - daily rf) / std(daily return) x sqrt(252) | **Risk-free rate 0%** (CLAUDE.md). Indian T-bills paid ~4-8% over 2010-2018, so this Sharpe is higher than an excess-return Sharpe; every run says so. |
| `max_drawdown` (+ peak, trough, recovery dates) | worst fall from a running peak | Recovery is the first day back at the old peak, or null if never. |
| `avg_turnover_per_rebalance` | mean of (bought + sold) / 2 / equity | Phase 5 definition. The first rebalance (investing the cash) counts as 50%. |
| `annual_turnover` | sum of every rebalance's turnover / years | 12 rebalances of 30% = 360% a year. |
| `total_fees`, `total_slippage`, `total_costs` | rupees | Cost rates are **placeholders** (docs/COSTS.md). |
| `costs_pct_of_initial_capital` | total costs / starting capital | |
| `annual_cost_drag` | total costs / average equity / years | Roughly how much yearly return costs took. |

The index has no turnover or cost fields (null).

Each metric is tested against a hand calculation or a direct pandas formula in
`tests/test_metrics.py`; the benchmarks in `tests/test_benchmarks.py` (the equal-weight
portfolio is checked against "buy 1/N at the next open and hold" in pandas).

## The run folder

`runs/<YYYY-MM-DD_HHMMSS>_<name>/` (the timestamp first, so folders sort by time). A run is
never overwritten. Everything is plain CSV / JSON / YAML / PNG so a notebook, a spreadsheet or
a dashboard can read it with pandas alone, without importing the engine.

| File | Contents |
|---|---|
| `manifest.json` | (Phase 8 adds `out_of_sample`, and for grid / cost / OOS runs an `evaluation` block; OOS runs also carry the `freeze` fingerprints) run id, time, series labels, git commit + whether there were uncommitted changes, Python/pandas versions, command, period, universe size, SHA-256 of each data file, and the caveat notes |
| `config.yaml` | the backtest config and data config exactly as used |
| `metrics.json` | `{series: {metric: value}}` for `strategy`, `equal_weight`, `nifty100` (NaN saved as null) |
| `metrics.csv` | the same, one row per metric, one column per series |
| `equity.csv` | `date, strategy, equal_weight, nifty100` in rupees |
| `drawdown.csv` | `date, strategy, equal_weight, nifty100`, each 0 or negative |
| `monthly_returns.csv` | long format: `month, series, return` |
| `rebalances.csv` | per signal date: equity, bought, sold, turnover, fees (`commission`), slippage, fills, number eligible, picks |
| `trades.csv` | every fill: date, symbol, side, quantity, fill price, gross value, fees, slippage |
| `equity.png` | equity curves on a log scale, so equal % moves look equal |
| `drawdown.png` | drawdowns of all three |
| `monthly_returns.png` | strategy's monthly returns heatmap with the full-year return |

To reproduce a run: check out the `git.commit` in its manifest, make sure the data files have
the same hashes, and run the `command` with that `config.yaml`. If `uncommitted_changes` is
true, the code that produced it is not exactly any commit; commit first for runs you keep.

The dashboard (docs/DASHBOARD.md) reads these folders. It only needs: list `runs/*/manifest.json`, then read `metrics.json`,
`equity.csv`, `drawdown.csv` and `monthly_returns.csv` of the chosen run.
