# Project: Event-Driven Backtesting Engine + Cross-Sectional Momentum (NSE)

## Purpose
A portfolio project for tech internships, preferably on finance-leaning teams / Indian fintechs.
The ENGINE is the main product; the strategy is a demo proving the engine is correct and realistic.
Goal is NOT to find alpha. Credible, honestly evaluated results > impressive-looking numbers.

## Status
Planning complete. Implementation not started yet.

## Environment
- MacBook (Apple M4), native arm64 Python managed with `uv`
- Libraries: pandas, numpy, pyarrow, yfinance, matplotlib, pytest
- Git + GitHub from day one
- Compute is not a constraint (daily data, ~100 stocks, ~17 years)

## Why event-driven (vs vectorized)
Replays time one bar at a time, the way a live system sees the market. This prevents look-ahead bias,
lets fills/costs be modeled realistically, and the same architecture could later point at live data.

## Architecture
Event queue + main loop. Four decoupled components behind clean interfaces:

DataHandler --MarketEvent--> Strategy --SignalEvent--> Portfolio --OrderEvent--> ExecutionHandler --FillEvent--> Portfolio

- DataHandler: streams daily bars for all symbols in date order; `get_latest_bars(symbol, n)` returns
  data only up to the current simulated date.
- Strategy: receives every MarketEvent, acts only on month-end rebalance dates; emits TARGET WEIGHTS
  ({symbol: weight}), not buy/sell calls.
- Portfolio: converts target weights into rebalancing orders (sells first, then buys); tracks cash,
  positions, equity curve, turnover, costs; enforces whole-share rounding, no leverage.
- ExecutionHandler: simulated broker; fills at next bar's open with slippage + transaction costs.
- Events are dataclasses: MarketEvent, SignalEvent, OrderEvent, FillEvent.

## Data
- Universe: Nifty 100 stocks (breadth matters for top-10 selection; liquid enough for realistic fills;
  relevant to Indian fintech employers).
- Prices: yfinance (`.NS` tickers), daily OHLCV, downloaded once and stored as Parquet.
- Benchmarks: Nifty 100 index AND an equal-weight portfolio of the whole universe.
- Constituents v1: current Nifty 100 list (survivorship bias acknowledged).
- Constituents v2 (upgrade): point-in-time membership rebuilt from NSE historical index change
  announcements; report the v1 vs v2 gap as a measured survivorship bias.
- Cleaning: missing days, bad prices, suspicious jumps; explicit choice of adjusted vs raw prices;
  NSE trading calendar built from data.

## Time period
- Download: 2008 – Nov 2026
- 2009: warm-up only (12-month lookback), no trades
- 2010–2018: in-sample (build, debug, look freely)
- 2019 – Nov 2026: out-of-sample (run ONCE after rules are frozen; includes the 2020 crash/rebound)
- Start date to be confirmed by plotting eligible-stock count over time (want ~40+ eligible).
- Known gap: 2008 crisis not in main backtest; optional stress-test appendix.

## Strategy: cross-sectional momentum (long-only)
- Signal: 12-1 momentum = return from 12 months ago to 1 month ago (skip most recent month to avoid
  short-term reversal).
- Eligibility: full 12 months of history, no missing recent prices.
- Selection: rank eligible stocks, hold top 10.
- Weighting: equal weight (volatility scaling is a possible upgrade).
- Rebalance: monthly; signal on last trading day's close, trade at next day's open.
- Long-only (shorting Indian cash equities overnight is not practical).
- All parameters in a config file.

## Execution / realism assumptions
- Fill at next bar's open (never at the same close used to decide).
- Transaction costs: brokerage, STT, exchange fees, stamp duty, GST — configurable approximation.
- Slippage: fixed bps per trade, configurable.
- Market orders only (limit orders = stretch goal).

## Evaluation
- Metrics: CAGR, annualized volatility, Sharpe, max drawdown, turnover, total costs paid.
- Plots: equity curve vs benchmarks, drawdown chart, monthly returns heatmap.
- Robustness instead of tuning: grid of lookback {6, 9, 12} x top-N {5, 10, 20}; results should be
  broadly similar, not dependent on one setting.
- Cost sensitivity: rerun with costs doubled.
- Specifically examine 2020 (momentum crash risk during sharp rebounds).
- Each run saves its config + results together for reproducibility.

## Correctness tests (critical — everything depends on these)
- Buy-and-hold through the engine matches a one-line pandas calculation.
- Look-ahead test: strategy cannot see future bars.
- Accounting test: cash + positions always reconcile.
- Equal-weight universe portfolio behaves sensibly.

## Build order
0. Setup: env, folder structure (data/, engine/, strategies/, tests/, notebooks/, reports/), git
1. Data: constituents, download script, Parquet storage, cleaning, trading calendar, eligibility plot
2. Engine core: events, loop, DataHandler, Portfolio, ExecutionHandler (single stock, no costs),
   buy-and-hold strategy
3. Prove correctness: the tests above
4. Realism: costs, slippage, whole shares; rerun tests
5. Multi-asset + target weights: synced data, weight-based rebalancing, turnover/cost tracking
6. Momentum strategy: rebalance dates, 12-1 signal, ranking, config file
7. Metrics + reporting: metrics, benchmarks, plots, saved runs
8. Honest evaluation: in-sample dev, frozen out-of-sample run, robustness grid, cost sensitivity
9. Survivorship upgrade (v2): point-in-time membership, report the bias gap
10. Polish: README (architecture diagram, design decisions, results, KNOWN LIMITATIONS), type hints,
    docstrings, short write-up/blog post

## Known limitations to state in the README
- Survivorship bias in v1 (current constituents).
- 2008 not covered in main backtest.
- Simplified cost and slippage models; no market impact or order book.
- Daily bars only; market orders only; long-only.
- Free data source (yfinance) quality limits.

## Guiding principles
- Don't tune parameters to make results look good; modest, honest results are more credible.
- One strategy done rigorously beats many shallow ones.
- Every design choice gets a one-line justification in the README.