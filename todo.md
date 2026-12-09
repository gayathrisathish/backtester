
**Phase 0: Setup**
- [x] Install a native arm64 Python (via `uv`) and create the project with a venv
- [x] Set up the folder structure: `data/`, `engine/`, `strategies/`, `tests/`, `notebooks/`, `reports/`
- [x] Start a git repo and push it to GitHub from day one
- [x] Add the basics: pandas, numpy, pyarrow, yfinance, matplotlib, pytest

**Phase 1: Data**
- [x] Get the current Nifty 100 constituent list (CSV from NSE / niftyindices). Downloaded on the Mac; `data/constituents/nifty100_current.csv` still needs committing
- [x] Write a download script: daily OHLCV for all 100 tickers plus the Nifty 100 index, from 2008 to Nov 2026
- [x] Save everything to Parquet, and never re-download inside the backtest
- [x] Clean the data: check for missing days, zero or negative prices, and suspicious jumps; decide on adjusted vs raw prices
- [x] Build an NSE trading calendar from the data
- [x] Plot eligible stocks over time to confirm the 2010 start makes sense (`reports/eligible_stocks.png`: 74 eligible in 2010, 85 by end 2018)

**Phase 2: Engine core (single stock, no costs)**
- [x] Event dataclasses: `MarketEvent`, `SignalEvent`, `OrderEvent`, `FillEvent`
- [x] Event queue and main loop
- [x] `DataHandler`: streams one bar at a time; `get_latest_bars(symbol, n)` returns data only up to "now"
- [x] `Portfolio`: tracks cash, positions and an equity curve
- [x] `ExecutionHandler`: fills at the next bar's open, no costs yet
- [x] Buy-and-hold strategy as the first test strategy

**Phase 3: Prove the engine is correct**
- [x] Test: buy-and-hold through the engine matches a one-line pandas calculation
- [x] Test: look-ahead. The strategy must not be able to see future bars
- [x] Test: cash and positions always reconcile (no money appearing from nowhere)

**Phase 4: Realism**
- [x] Transaction cost model (brokerage, STT, exchange fees, stamp duty, GST), configurable
- [x] Slippage in basis points, configurable
- [x] Whole-share rounding, so you can't buy 3.7 shares
- [x] Rerun the Phase 3 tests

**Phase 5: Multi-asset and target weights**
- [x] DataHandler streams all stocks in sync, by date
- [x] Strategy emits target weights (`{symbol: weight}`) instead of buy/sell signals
- [x] Portfolio turns target weights into rebalancing orders (sells first, then buys)
- [x] Track turnover and costs per rebalance
- [x] Test: an equal-weight portfolio of all stocks behaves sensibly

**Phase 6: The momentum strategy**
- [x] Detect month-end rebalance dates from the trading calendar
- [x] 12-1 momentum signal, with an eligibility filter (12 months of history, no gaps)
- [x] Rank, pick the top 10, equal weight
- [x] Put all parameters in a config file (lookback, skip, top N, costs, dates)

**Phase 7: Metrics and reporting**
- [x] Metrics: CAGR, volatility, Sharpe, max drawdown, turnover, total costs
- [x] Benchmarks: the Nifty 100 index and an equal-weight universe
- [x] Plots: equity curve vs benchmarks, drawdown chart, monthly returns heatmap
- [x] Save each run's config and results together so runs can be reproduced
- [x] Dashboard to browse and compare saved runs (docs/DASHBOARD.md)

**Phase 8: Honest evaluation**
- [x] Tooling: grid, cost sensitivity, freeze + one-time out-of-sample guard, 2020 check (docs/EVALUATION.md)
- [x] Develop and debug on 2010–2018 only
- [x] Freeze the rules, then run 2019–Nov 2026 once (`evaluation/frozen_rules.json`, `evaluation/oos_log.json`)
- [x] Robustness grid: lookback of 6, 9 or 12 months × top 5, 10 or 20
- [x] Cost sensitivity: rerun with costs doubled
- [x] Look at the 2020 crash and rebound specifically (momentum crash check)

**Phase 9: Survivorship upgrade (v2, optional but strong)**
- [x] Collect NSE's historical Nifty 100 index change announcements (public reconstruction from NSE press releases, 2015 onward; 3 releases checked by hand; data/constituents/pit/SOURCE.md)
- [x] Build point-in-time membership: which stocks were in the index on each date (`membership.py`, `universe=` option in the strategy and equal-weight benchmark)
- [x] Rerun with point-in-time membership and report the v1 vs v2 gap, 2015-2018 and 2019-Nov 2026 (`reports/survivorship/`, docs/SURVIVORSHIP.md)

**Phase 10: Polish**
- [x] README: what the project is, architecture diagram, design decisions, results, **known limitations**
- [x] Clean up the code, add type hints and docstrings, make sure the tests pass
- [x] A short write-up or blog post of the findings (docs/WRITEUP.md)
