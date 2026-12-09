# Phase 8: honest evaluation

Code: `src/backtester/experiment.py` (one backtest + benchmarks, shared by every script),
`evaluation.py` (grid and cost summaries), `freeze.py` (freeze record, one-time guard),
`crash_check.py` (the 2020 check). Scripts in `scripts/`. Settings: the Phase 8 sections at the
end of `config/backtest.yaml`. Tests: `tests/test_evaluation.py` (synthetic data only).

## The order, and why

| Step | Command | Touches 2019+ data? |
|---|---|---|
| 1. In-sample review | `scripts/run_momentum.py` (and the dashboard) | No |
| 2. Robustness grid | `scripts/run_robustness_grid.py` | No |
| 3. Cost sensitivity | `scripts/run_cost_sensitivity.py` | No |
| 4. Freeze the rules | `scripts/freeze_rules.py`, then commit the file | No (it fingerprints the data files, it does not read prices) |
| 5. Out-of-sample, once | `scripts/run_out_of_sample.py`, then commit | **Yes, once** |
| 6. 2020 check | `scripts/analyze_2020.py` | Reads the saved step-5 run only |

Steps 1-3 refuse any `end` after `in_sample_end` (2018-12-31), and they filter the Parquet
files while reading them, so 2019+ prices never reach memory. The guard is inside
`run_momentum_experiment` itself, not only in the scripts.

## Commands (on your Mac, from `~/code/backtester`)

```
git checkout main && git pull                       # get the merged Phase 8 code
uv run pytest                                        # everything should pass

uv run python scripts/run_momentum.py                # 1. main rules, in-sample
uv run python scripts/run_robustness_grid.py         # 2. 9 runs, a few minutes
uv run python scripts/run_cost_sensitivity.py        # 3. 2 runs
uv run streamlit run dashboard/app.py                # look at all of it
```

When you are happy with the in-sample work and will not change any rule again:

```
git status                                           # should say "nothing to commit"
uv run python scripts/freeze_rules.py --note "in-sample review done"   # type FREEZE
git add evaluation/frozen_rules.json
git commit -m "Freeze strategy rules before the out-of-sample run"
git push

uv run python scripts/run_out_of_sample.py           # type RUN. This is the one time.
uv run python scripts/analyze_2020.py
git add evaluation/oos_log.json runs/ reports/evaluation/
git commit -m "Out-of-sample run and 2020 check"
git push
```

(If you work on a branch for this, push it and open a PR as usual instead of pushing main.)

## What each step produces

- **Grid** (`robustness_grid`: lookback {6, 9, 12} x top N {5, 10, 20}): a normal run folder
  per setting in `runs/` (`grid-momentum-<lb>-1-top<n>`, viewable in the dashboard), plus
  `reports/evaluation/<time>_robustness-grid/` with `grid.csv`, `spread.csv`, `grid.png` (CAGR,
  Sharpe, max drawdown, CAGR minus equal weight) and `summary.md`. The frozen setting (12-1,
  top 10) is outlined; no cell is marked "best", and the summary reports the min / median / max
  and how many settings beat equal weight. The question is "do the conclusions depend on one
  setting?", not "which setting wins?".
- **Cost sensitivity** (`cost_sensitivity`: x1, x2): runs `costs-x1-...`, `costs-x2-...`, and
  `reports/evaluation/<time>_cost-sensitivity/` (`costs.csv`, `costs.png`, `summary.md`). The
  equal-weight benchmark pays the same scaled costs.
- **Out-of-sample**: one run folder `oos-momentum-12-1-top10` covering 2019-01-01 to
  2026-11-30. Its manifest has `"out_of_sample": true` and the freeze fingerprints; the
  dashboard shows it with an "Out-of-sample" badge (it was hidden by default until the
  one-time run had been made).
- **2020 check**: `reports/evaluation/<time>_2020-check/` with `windows.csv` (crash fall, 3- and
  6-month rebound, full year, for all three series and momentum minus each benchmark),
  `monthly.csv`, `rebalances.csv` (what was held and what changed at each 2020 month-end),
  `drawdowns.csv`, `2020.png` and `summary.md`.

## How the one-time rule is enforced

`freeze_rules.py` saves `evaluation/frozen_rules.json`: the rules (capital, `momentum`,
`execution`, `out_of_sample` dates, in-sample end, Sharpe settings), a SHA-256 fingerprint of
them, a fingerprint of the engine code (every file in `src/backtester/` plus the OOS script),
the SHA-256 of each data file, and the git commit. Paths are not part of the rules, so moving
the repo changes nothing.

`run_out_of_sample.py` refuses unless:
1. the freeze file exists;
2. the rules, code and data all still match it (it names what changed if not);
3. `evaluation/oos_log.json` has no earlier attempt.

It logs the attempt as `started` before reading any 2019+ price, then marks it `completed` (or
`failed`, even on Ctrl+C). A second run needs `--force-rerun --reason "..."`, and the reason is
logged next to the first attempt, so a re-run is possible (say, after a crash) but never hidden.
Re-freezing needs `--refreeze --reason "..."` and keeps the old record under `superseded`; once
the out-of-sample run has been attempted, re-freezing is refused.

This guards against accidents and leaves a paper trail; it is not security (files can be
deleted). Committing the freeze file BEFORE the run is what makes the trail believable: the
commit time shows the rules were fixed before any out-of-sample number existed.

## Design choices

| Choice | Why |
|---|---|
| Out-of-sample = the main rules only; grid and doubled costs stay in-sample | Your decision (2026-12-09): matches "run once" literally and is the simplest story to defend. |
| OOS starts fresh with ₹10,00,000 on 2019-01-01, 2018 as lookback history only | A clean, separate test. Like January 2010 in-sample, January 2019 is in cash: the first signal is the end of January. |
| "Costs doubled" = every fee rate and flat rupee amount x2, slippage x2, GST rate unchanged | GST is 18% of the fees; doubling the fees already doubles GST paid. A test checks every trade's fee is exactly 2x. |
| The grid reuses one equal-weight benchmark | It is identical for every cell (same dates, costs, universe); the cache key covers all of that. A test checks the cached grid cell matches a plain `run_momentum.py` run exactly. |
| Summaries in `reports/evaluation/`, individual backtests in `runs/` | The dashboard treats every `runs/` folder as one backtest; the summaries list their run ids. |
| Crash peak and trough found in the Nifty 100 inside `analysis_2020`'s search window | No hand-picked dates; the same dates are applied to all three series. |
| The 2020 check reads the saved run, never re-runs | So looking at 2020 as often as you like does not break the one-time rule. |

## Caveats to state with any result

Survivorship bias (today's Nifty 100 list; Phase 9 measures it, docs/SURVIVORSHIP.md), placeholder cost rates,
Sharpe at 0% risk-free, Nifty 100 as a price index (no dividends), daily bars and market
orders only.
